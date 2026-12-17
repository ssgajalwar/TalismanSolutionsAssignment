"""Post-generation safety checks.

1. **Grounding**: every item's `source_quote` must fuzzy-match the transcript, otherwise it is
   flagged as a possible hallucination.
2. **Subjective-vs-Objective (bonus)**: three signals for each Objective item:
     a. the generator's own `basis` label,
     b. deterministic lexical rules (patient-report verbs, patient-rated scales, history cues),
     c. an independent LLM judge (optional; skipped if no client is given). The judge sees each item's
        quote plus +/-2 sentences of surrounding transcript, so it can tell a symptom question
        ("do you notice any swelling?" - "no") from an exam maneuver the patient answers ("that hurts").
   Decision policy when the judge ran (it alone never moves an item: it must agree with another signal):
     * a high-precision rule fires (n/10 score, home reading)          -> move to Subjective
     * judge says patient_reported AND (generator label OR a rule) agree -> move to Subjective
     * judge says patient_reported, nothing else agrees                 -> keep, flag for human review
     * generator label or a rule says patient, the judge disagrees      -> keep, flag for human review
     * a rule fires but the judge returned no verdict for the item      -> keep, flag for human review
     * generator label says patient, judge returned no verdict          -> move (the generator's own label)
   Rules-only policy (judge off, or the judge call failed):
     * generator label, a high-precision rule, or any rule says patient -> move to Subjective
   Every decision is written to the validation report so it can be audited.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from rapidfuzz import fuzz

from .schema import SOAPDocument, SOItem

if TYPE_CHECKING:
    from .llm import LLMClient

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- grounding

GROUNDING_THRESHOLD = 85  # min fuzz.ratio (0-100) for quotes longer than SHORT_QUOTE_MAX_TOKENS
SHORT_QUOTE_THRESHOLD = 92  # stricter bar for short quotes, which fuzzy-match almost anything
SHORT_QUOTE_MAX_TOKENS = 6  # quotes with at most this many tokens use SHORT_QUOTE_THRESHOLD
MIN_QUOTE_TOKENS = 3  # shorter quotes must match the transcript exactly (token-wise)


def _norm(s: str) -> str:
    s = s.lower().replace("’", "'")  # noqa: RUF001  # deliberate: fold curly apostrophes
    s = re.sub(r"[^a-z0-9'%/ ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def grounding_threshold_for(quote: str, threshold: int = GROUNDING_THRESHOLD) -> int:
    """Threshold a quote must reach: stricter for short quotes."""
    n = len(_norm(quote).split())
    return SHORT_QUOTE_THRESHOLD if n <= SHORT_QUOTE_MAX_TOKENS else threshold


def _align(q: str, tt: list[str]) -> tuple[float, int, int]:
    """Best alignment of the normalized quote `q` against transcript tokens `tt`: (score, start, end).

    `start`/`end` are token indices (end exclusive), or (-1, -1) when nothing was compared.
    """
    qt = q.split()
    n = len(qt)
    for i in range(len(tt) - n + 1):
        if tt[i : i + n] == qt:
            return 100.0, i, i + n
    if n < MIN_QUOTE_TOKENS:
        return 0.0, -1, -1
    best: tuple[float, int, int] = (0.0, -1, -1)
    for size in (n - 1, n, n + 1):
        for i in range(len(tt) - size + 1):
            score = fuzz.ratio(q, " ".join(tt[i : i + size]))
            if score > best[0]:
                best = (float(score), i, i + size)
    return best


def grounding_score(quote: str, transcript_norm: str) -> float:
    """Token-level alignment of `quote` against the normalized transcript (0-100).

    Exact token-sequence match -> 100. Quotes under MIN_QUOTE_TOKENS tokens get no fuzzy credit.
    Otherwise the quote is compared (fuzz.ratio) with every transcript window of the same token
    length, +/-1 token to tolerate ASR insertions/deletions, and the best window wins. ratio on
    equal-length windows is used rather than partial_ratio: partial_ratio would match the quote
    against any character substring and is what made short invented quotes pass.
    """
    q = _norm(quote)
    if not q:
        return 0.0
    if f" {q} " in f" {transcript_norm} ":
        return 100.0
    return _align(q, transcript_norm.split())[0]


CONTEXT_SENTENCES = 2  # sentences (Whisper segments end in punctuation) given to the judge on each side of a quote
MAX_CONTEXT_CHARS = 1200  # unpunctuated transcripts: fall back to a token window of CONTEXT_FALLBACK_TOKENS a side
CONTEXT_FALLBACK_TOKENS = 40
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def quote_context(quote: str, transcript: str, window: int = CONTEXT_SENTENCES) -> str:
    """The sentence(s) holding `quote` plus `window` sentences either side; "" if the quote is not grounded.

    The quote is located with the same token-window alignment as `grounding_score`. Splitting only at whitespace
    keeps the normalized tokens of the sentences identical to those of the whole transcript.
    """
    q = _norm(quote)
    if not q:
        return ""
    sentences = [s for s in _SENTENCE_SPLIT.split(transcript.strip()) if s]
    tokens: list[str] = []
    owner: list[int] = []  # sentence index of each normalized token
    for si, sent in enumerate(sentences):
        toks = _norm(sent).split()
        tokens.extend(toks)
        owner.extend([si] * len(toks))
    score, start, end = _align(q, tokens)
    if start < 0 or score < grounding_threshold_for(quote):
        return ""
    first, last = owner[start], owner[end - 1]
    context = " ".join(sentences[max(0, first - window) : last + window + 1])
    if len(context) > MAX_CONTEXT_CHARS:
        context = " ".join(tokens[max(0, start - CONTEXT_FALLBACK_TOKENS) : end + CONTEXT_FALLBACK_TOKENS])
    return context


# --------------------------------------------------------------------------- S/O rules

_SUBJECTIVE_PATTERNS: dict[str, re.Pattern[str]] = {
    "report_verb": re.compile(
        r"\b(reports?|reported|reporting|states?|stated|says|said|complain(?:s|ed|ing)?|c/o|"
        r"denies|denied|feels|felt|describes?|described|endorses?|endorsed|admits|notes that|"
        r"per (?:the )?patient|according to (?:the )?patient|patient (?:believes|thinks|worries))\b",
        re.I,
    ),
    # "rates the pain", "rated it" (but NOT "heart rate"), or an n/10 or "n out of 10" score.
    "patient_rated_scale": re.compile(
        r"\b(?:rates?|rated)\s+(?:the|his|her|their|it|its|pain)\b|"
        r"\b\d{1,2}\s*(?:/|out of)\s*10\b",
        re.I,
    ),
    "history_cue": re.compile(
        r"\b(history of|h/o|has been (?:having|feeling|experiencing)|since (?:last|yesterday)|"
        r"started (?:\w+ )?(?:days?|weeks?|months?) ago)\b",
        re.I,
    ),
    "home_measurement": re.compile(r"\b(at home|home (?:readings?|blood pressure|glucose))\b", re.I),
}


# Rules precise enough to act on even if the judge disagrees.
HIGH_PRECISION_RULES = {"patient_rated_scale", "home_measurement"}


def lexical_subjective_hits(item: SOItem) -> list[str]:
    """Names of the rules that suggest this item is patient-reported."""
    blob = f"{item.text} || {item.source_quote}"
    return [name for name, pat in _SUBJECTIVE_PATTERNS.items() if pat.search(blob)]


# --------------------------------------------------------------------------- report types


@dataclass
class GroundingIssue:
    encounter: int
    section: str
    text: str
    source_quote: str
    score: float


@dataclass
class SODecision:
    encounter: int
    text: str
    source_quote: str
    self_label: str
    rule_hits: list[str]
    judge_label: str | None
    judge_reason: str | None
    action: str  # "kept" | "moved_to_subjective" | "flagged_for_review"


@dataclass
class ValidationReport:
    grounding_threshold: int = GROUNDING_THRESHOLD
    short_quote_threshold: int = SHORT_QUOTE_THRESHOLD
    ungrounded_items: list[GroundingIssue] = field(default_factory=list)
    so_decisions: list[SODecision] = field(default_factory=list)
    judge_used: bool = False
    judge_skipped_reason: str | None = None  # "disabled_by_config" | "disabled_by_request" (a choice, not a failure)
    judge_error: str | None = None  # "<ExceptionType>: <fixed description>"; never contains content

    @property
    def moved(self) -> list[SODecision]:
        return [d for d in self.so_decisions if d.action == "moved_to_subjective"]

    @property
    def flagged(self) -> list[SODecision]:
        return [d for d in self.so_decisions if d.action == "flagged_for_review"]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["summary"] = {
            "ungrounded_items": len(self.ungrounded_items),
            "objective_items_checked": len(self.so_decisions),
            "moved_to_subjective": len(self.moved),
            "flagged_for_review": len(self.flagged),
            "judge_used": self.judge_used,
            "judge_skipped_reason": self.judge_skipped_reason,
            "judge_error": self.judge_error,
        }
        return d


# --------------------------------------------------------------------------- checks


def check_grounding(doc: SOAPDocument, transcript: str, threshold: int = GROUNDING_THRESHOLD) -> list[GroundingIssue]:
    t = _norm(transcript)
    issues = []
    for ei, enc in enumerate(doc.encounters):
        for section in ("subjective", "objective", "assessment", "plan"):
            for item in getattr(enc, section):
                score = grounding_score(item.source_quote, t)
                if score < grounding_threshold_for(item.source_quote, threshold):
                    issues.append(GroundingIssue(ei, section, item.text, item.source_quote, round(score, 1)))
    return issues


def judge_objective_items(
    doc: SOAPDocument, llm: LLMClient, model: str | None = None, transcript: str = ""
) -> dict[tuple[int, int], tuple[str, str]]:
    """Ask an independent LLM pass to classify every Objective item. Returns {(enc, idx): (label, reason)}.

    Each item goes with its surrounding transcript (`quote_context`), so the judge can see who said what.
    """
    from .prompts import so_judge_messages

    index: dict[int, tuple[int, int]] = {}
    items: list[tuple[int, str, str, str]] = []
    for ei, enc in enumerate(doc.encounters):
        for oi, it in enumerate(enc.objective):
            n = len(items) + 1
            index[n] = (ei, oi)
            items.append((n, it.text, it.source_quote, quote_context(it.source_quote, transcript)))
    if not items:
        return {}
    out, _ = llm.chat_json(so_judge_messages(items), model=model, max_tokens=2048)
    verdicts: dict[tuple[int, int], tuple[str, str]] = {}
    for v in out.get("verdicts", []):
        try:
            key = index.get(int(v.get("id", -1)))
            label = v.get("label")
        except (ValueError, TypeError, AttributeError):
            continue  # malformed single verdict: skip it, keep the rest
        if key and label in ("patient_reported", "clinician_observed"):
            verdicts[key] = (label, str(v.get("reason", "")))
    return verdicts


NO_VERDICT_REASON = "no verdict returned for this item"


def _so_action(self_label: str, hits: list[str], judge_used: bool, judge_label: str | None) -> str:
    """The decision table in the module docstring."""
    if HIGH_PRECISION_RULES.intersection(hits):
        return "moved_to_subjective"
    generator_says_patient = self_label == "patient_reported"
    if not judge_used:  # rules-only policy
        return "moved_to_subjective" if generator_says_patient or hits else "kept"
    if judge_label == "patient_reported":
        return "moved_to_subjective" if generator_says_patient or hits else "flagged_for_review"
    if judge_label == "clinician_observed":
        return "flagged_for_review" if generator_says_patient or hits else "kept"
    # judge ran but returned no verdict for this item
    if hits:
        return "flagged_for_review"
    return "moved_to_subjective" if generator_says_patient else "kept"


def enforce_subjective_objective(
    doc: SOAPDocument, llm: LLMClient | None = None, judge_model: str | None = None, transcript: str = ""
) -> tuple[SOAPDocument, list[SODecision], bool, str | None]:
    """Return a corrected copy of `doc` in which no patient-reported content remains in Objective.

    Also returns whether the judge was used and, if it failed, a content-free `judge_error`;
    on failure the rules-only policy applies (same as when no judge is given).
    """
    doc = doc.model_copy(deep=True)
    verdicts: dict[tuple[int, int], tuple[str, str]] = {}
    judge_used, judge_error = llm is not None, None
    if llm is not None:
        try:
            verdicts = judge_objective_items(doc, llm, judge_model, transcript)
        except Exception as e:  # any judge failure must not fail the request
            judge_used, verdicts = False, {}
            judge_error = f"{type(e).__name__}: judge call failed"  # never str(e): may hold PHI
            log.warning("S/O judge failed (%s); using rules only", type(e).__name__)
    decisions: list[SODecision] = []

    for ei, enc in enumerate(doc.encounters):
        keep, move = [], []
        for oi, item in enumerate(enc.objective):
            hits = lexical_subjective_hits(item)
            judge_label, judge_reason = verdicts.get((ei, oi), (None, None))

            action = _so_action(item.basis, hits, judge_used, judge_label)
            if judge_used and judge_label is None and action == "flagged_for_review":
                judge_reason = NO_VERDICT_REASON

            decisions.append(
                SODecision(ei, item.text, item.source_quote, item.basis, hits, judge_label, judge_reason, action)
            )
            if action == "moved_to_subjective":
                move.append(item.model_copy(update={"basis": "patient_reported"}))
            else:
                keep.append(item)
        enc.objective = keep
        enc.subjective = enc.subjective + move
    return doc, decisions, judge_used, judge_error


def validate(
    doc: SOAPDocument, transcript: str, llm: LLMClient | None = None, judge_model: str | None = None
) -> tuple[SOAPDocument, ValidationReport]:
    """Run all checks. Returns the corrected document and an audit report."""
    fixed, decisions, judge_used, judge_error = enforce_subjective_objective(doc, llm, judge_model, transcript)
    report = ValidationReport(
        so_decisions=decisions,
        judge_used=judge_used,
        judge_error=judge_error,
        ungrounded_items=check_grounding(fixed, transcript),
    )
    return fixed, report
