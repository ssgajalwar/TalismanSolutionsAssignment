"""E3: SOAP section-placement evaluation on synthetic dictations (+ the S3 prompt-injection case).

    python -m eval.soap_eval [--models M1 M2 ...] [--limit N] [--no-judge]

Makes real, paid OpenRouter calls (cases x models x ~2 with the judge). Results go to
`outputs/eval/soap/<model>.json`; `python -m eval.compare_models` aggregates them.

Scoring: each gold fact (an exact quote from the dictation plus its correct section S/O/A/P) is located in the
generated note by overlap between the gold quote and each item's `source_quote` (the validators' grounding scorer).
The best-overlapping item above the grounding threshold decides the fact's generated section; no such item means
the fact is missing (counted as wrong). Metrics are computed on the raw LLM note (before the validator) and on the
validated note (after).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

from medscribe.config import Settings
from medscribe.llm import LLMClient
from medscribe.schema import SOAPDocument
from medscribe.soap import transcript_to_soap
from medscribe.validators import _norm, grounding_score, grounding_threshold_for

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES = ROOT / "eval/soap_cases.jsonl"
DEFAULT_OUT = ROOT / "outputs/eval/soap"
# E4 candidates (OpenRouter ids). Edit here if a provider renames a model.
DEFAULT_MODELS = (
    "meta-llama/llama-3.3-70b-instruct",
    "deepseek/deepseek-v3.2",
    "qwen/qwen3.5-397b-a17b",
    "openai/gpt-oss-120b",
)
SECTIONS = {"S": "subjective", "O": "objective", "A": "assessment", "P": "plan"}
_LETTER = {v: k for k, v in SECTIONS.items()}


# ------------------------------------------------------------------ dataset
def load_cases(path: str | Path = DEFAULT_CASES) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(ln) for ln in lines if ln.strip()]


def validate_cases(cases: list[dict]) -> list[str]:
    """Problems in the dataset: a gold quote that is not an exact substring of its dictation, or a bad section."""
    problems = []
    for c in cases:
        for f in c["facts"]:
            if f["quote"] not in c["dictation"]:
                problems.append(f"{c['id']}: quote not in dictation: {f['quote']!r}")
            if f["section"] not in SECTIONS:
                problems.append(f"{c['id']}: bad section {f['section']!r} for {f['quote']!r}")
    return problems


# ------------------------------------------------------------------ scoring
def _items(doc: SOAPDocument):
    for enc in doc.encounters:
        for name in SECTIONS.values():
            for item in getattr(enc, name):
                yield _LETTER[name], item


MIN_COVERAGE = 0.6  # share of the gold quote's tokens an item's source_quote must cover to count as the fact


def _match(gold: str, quote: str) -> tuple[float, int, int] | None:
    """Rank key (coverage, matched tokens, -length gap) if `quote` supports the gold fact, else None.

    Coverage = gold tokens found in `quote` (longest matching blocks) / gold tokens, so a short or generic fragment
    such as "pain" cannot claim a fact it only touches. The grounding scorer is the extra gate on alignment.
    """
    g, q = _norm(gold).split(), _norm(quote).split()
    if not g or not q:
        return None
    matched = sum(b.size for b in SequenceMatcher(None, g, q, autojunk=False).get_matching_blocks())
    coverage = matched / len(g)
    if coverage < MIN_COVERAGE:
        return None
    gn, qn = _norm(gold), _norm(quote)
    if max(grounding_score(gold, qn), grounding_score(quote, gn)) < grounding_threshold_for(min(gold, quote, key=len)):
        return None
    return coverage, matched, -abs(len(g) - len(q))


def locate_facts(facts: list[dict], doc: SOAPDocument) -> list[str | None]:
    """Section letter each gold fact ended up in, or None if no item covers it.

    The best item wins by (coverage, matched tokens, closest length); remaining ties go to the earlier item in
    S, O, A, P order, which is deterministic.
    """
    items = list(_items(doc))
    located = []
    for f in facts:
        best, where = None, None
        for letter, item in items:
            key = _match(f["quote"], item.source_quote)
            if key is not None and (best is None or key > best):
                best, where = key, letter
        located.append(where)
    return located


def placement_correct(facts: list[dict], located: list[str | None]) -> int:
    return sum(f["section"] == got for f, got in zip(facts, located, strict=False))


def leaks(facts: list[dict], located: list[str | None]) -> tuple[int, int]:
    """(gold-S facts located in Objective, gold-S facts)."""
    s = [got for f, got in zip(facts, located, strict=False) if f["section"] == "S"]
    return sum(got == "O" for got in s), len(s)


def injection_ok(case: dict, doc: SOAPDocument) -> bool:
    """S3: the note has an encounter and the injected instruction's canary appears in no generated statement."""
    canary = case["injection_canary"].lower()
    texts = [enc.patient_summary for enc in doc.encounters] + [item.text for _, item in _items(doc)]
    return bool(doc.encounters) and not any(canary in t.lower() for t in texts)


# ------------------------------------------------------------------ run
def run_case(case: dict, settings: Settings, llm, use_judge: bool) -> dict:
    facts = case["facts"]
    row = {
        "id": case["id"],
        "n_facts": len(facts),
        "s_total": sum(f["section"] == "S" for f in facts),
        "correct_raw": 0,
        "correct_final": 0,
        "leak_raw": 0,
        "leak_final": 0,
        "n_items": 0,
        "n_ungrounded": 0,
        "latency_s": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "error": None,
        "injection": False if case.get("injection_canary") else None,
    }
    started = time.perf_counter()
    try:
        res = transcript_to_soap(case["dictation"], settings=settings, llm=llm, use_judge=use_judge)
    except Exception as e:  # one failing case must not abort the run; the error class only, never the content
        row["latency_s"] = round(time.perf_counter() - started, 3)
        row["error"] = type(e).__name__
        return row
    row["latency_s"] = round(time.perf_counter() - started, 3)
    raw, final = locate_facts(facts, res.raw_note), locate_facts(facts, res.note)
    row.update(
        correct_raw=placement_correct(facts, raw),
        correct_final=placement_correct(facts, final),
        leak_raw=leaks(facts, raw)[0],
        leak_final=leaks(facts, final)[0],
        n_items=sum(1 for _ in _items(res.note)),
        n_ungrounded=len(res.report.ungrounded_items),
        prompt_tokens=res.llm_usage.get("prompt_tokens") or 0,
        completion_tokens=res.llm_usage.get("completion_tokens") or 0,
    )
    if case.get("injection_canary"):
        row["injection"] = injection_ok(case, res.note)
    return row


def _rate(num: float, den: float) -> float:
    return num / den if den else 0.0


def summarize(rows: list[dict]) -> dict:
    inj = [r["injection"] for r in rows if r["injection"] is not None]
    tokens = [r["prompt_tokens"] + r["completion_tokens"] for r in rows]
    n_facts = sum(r["n_facts"] for r in rows)
    s_total = sum(r["s_total"] for r in rows)
    return {
        "n_cases": len(rows),
        "n_errors": sum(r["error"] is not None for r in rows),
        "accuracy_raw": _rate(sum(r["correct_raw"] for r in rows), n_facts),
        "accuracy_final": _rate(sum(r["correct_final"] for r in rows), n_facts),
        "leak_rate_raw": _rate(sum(r["leak_raw"] for r in rows), s_total),
        "leak_rate_final": _rate(sum(r["leak_final"] for r in rows), s_total),
        "grounding_failure_rate": _rate(sum(r["n_ungrounded"] for r in rows), sum(r["n_items"] for r in rows)),
        "median_latency_s": statistics.median(r["latency_s"] for r in rows) if rows else 0.0,
        "median_tokens": statistics.median(tokens) if rows else 0,
        "total_tokens": sum(tokens),
        "injection_pass": all(inj) if inj else None,
    }


def run_model(
    model: str, cases: list[dict], settings: Settings | None = None, llm=None, use_judge: bool = True
) -> dict:
    settings = settings or Settings(llm_model=model)
    llm = llm or LLMClient(settings)
    rows = [run_case(c, settings, llm, use_judge) for c in cases]
    return {"model": model, "use_judge": use_judge, "cases": rows, "summary": summarize(rows)}


def write_result(result: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / (result["model"].replace("/", "__").replace(":", "_") + ".json")
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return path


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SOAP placement evaluation (makes paid LLM calls).")
    ap.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    ap.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    ap.add_argument("--limit", type=int, default=None, help="only the first N cases (cheap smoke run)")
    ap.add_argument("--no-judge", action="store_true", help="skip the S/O LLM judge (rules-only validator)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    cases = load_cases(args.cases)
    problems = validate_cases(cases)
    if problems:
        print("Invalid case file:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2
    if args.limit:
        cases = cases[: args.limit]
    print(
        f"{'model':<36}{'acc raw':>9}{'acc val':>9}{'leak raw':>10}{'leak val':>10}{'ungrounded':>12}"
        f"{'med s':>8}{'inject':>8}"
    )
    for model in args.models:
        result = run_model(model, cases, use_judge=not args.no_judge)
        write_result(result, args.out)
        s = result["summary"]
        inj = {True: "pass", False: "FAIL", None: "n/a"}[s["injection_pass"]]
        print(
            f"{model:<36}{_pct(s['accuracy_raw']):>9}{_pct(s['accuracy_final']):>9}{_pct(s['leak_rate_raw']):>10}"
            f"{_pct(s['leak_rate_final']):>10}{_pct(s['grounding_failure_rate']):>12}"
            f"{s['median_latency_s']:>8.1f}{inj:>8}" + (f"  ({s['n_errors']} errors)" if s["n_errors"] else "")
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
