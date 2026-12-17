"""E1 + E2: ASR word/character error rate and medical-term recall.

    python -m eval.asr_eval            # matrix: {large-v3, large-v3-turbo} x {vocabulary prompt on, off}

Needs a hand-corrected reference (`eval/reference_transcript.txt`, see eval/README.md). Each hypothesis is cached in
`outputs/eval/asr/<model>-<prompt|noprompt>.txt`, so reruns do not retranscribe; delete a file to force a rerun.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import jiwer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = ROOT / "eval/reference_transcript.txt"
DEFAULT_TERMS = ROOT / "eval/medical_terms.txt"
DEFAULT_OUT = ROOT / "outputs/eval/asr"
DEFAULT_MODELS = ("large-v3", "large-v3-turbo")

MISSING_REFERENCE_MSG = (
    "Reference transcript not found: {path}\n"
    "Create eval/reference_transcript.txt by hand-correcting outputs/transcript_raw.txt "
    "(listen to the audio and fix every error; see eval/README.md)."
)

# Applied to reference and hypothesis alike: lowercase, hyphens/slashes to spaces, decimal points spelled out
# ("98.6" -> "98 point 6", so decimals stay distinct), remaining punctuation dropped, whitespace collapsed.
_NORMALIZE = jiwer.Compose(
    [
        jiwer.ToLowerCase(),
        jiwer.SubstituteRegexes({r"(?<=\d)\.(?=\d)": " point ", r"[-/]": " "}),
        jiwer.RemovePunctuation(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
    ]
)


def normalize(text: str) -> str:
    return _NORMALIZE(text)


def wer_cer(reference: str, hypothesis: str) -> tuple[float, float]:
    ref, hyp = normalize(reference), normalize(hypothesis)
    return jiwer.wer(ref, hyp), jiwer.cer(ref, hyp)


# ------------------------------------------------------------------ E2
def load_terms(path: str | Path) -> list[str]:
    """One term per line; blank lines and `#` comments are ignored."""
    lines = (ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines())
    return [ln for ln in lines if ln and not ln.startswith("#")]


def term_recall(terms: list[str], hypothesis: str) -> tuple[float | None, list[str]]:
    """Share of terms found as a whole phrase (case-insensitive, normalized) in the hypothesis, and the misses.
    Returns (None, []) when there are no terms."""
    if not terms:
        return None, []
    hay = f" {normalize(hypothesis)} "
    missed = [t for t in terms if f" {normalize(t)} " not in hay]
    return (len(terms) - len(missed)) / len(terms), missed


# ------------------------------------------------------------------ matrix
def hypothesis_for(model: str, use_prompt: bool, out_dir: Path, transcribe: Callable[[str, bool], str]) -> str:
    """Cached hypothesis for one matrix cell; `transcribe(model, use_prompt)` runs only on a cache miss."""
    path = Path(out_dir) / f"{model}-{'prompt' if use_prompt else 'noprompt'}.txt"
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    text = transcribe(model, use_prompt).strip()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    return text


def _whisper_transcribe(audio: Path, backend: str) -> Callable[[str, bool], str]:
    def run(model: str, use_prompt: bool) -> str:
        from medscribe.transcribe import Transcriber
        from medscribe.vocab import MEDICAL_PROMPT

        t = Transcriber(model=model, backend=backend, initial_prompt=MEDICAL_PROMPT if use_prompt else None)
        return t.transcribe(audio).text

    return run


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ASR evaluation: WER/CER and medical-term recall.")
    ap.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    ap.add_argument("--terms", type=Path, default=DEFAULT_TERMS)
    ap.add_argument("--audio", type=Path, default=None, help="default: AUDIO_FILE from settings")
    ap.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    ap.add_argument("--backend", default="auto", choices=["auto", "mlx", "faster-whisper"])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    if not args.reference.exists():
        print(MISSING_REFERENCE_MSG.format(path=args.reference), file=sys.stderr)
        return 2
    reference = args.reference.read_text(encoding="utf-8")
    terms = load_terms(args.terms) if args.terms.exists() else []
    if args.audio is None:
        from medscribe.config import get_settings

        args.audio = get_settings().audio_file
    transcribe = _whisper_transcribe(args.audio, args.backend)

    print(f"{'model':<18}{'vocab prompt':<14}{'WER':>8}{'CER':>8}{'term recall':>14}")
    for model in args.models:
        for use_prompt in (True, False):
            hyp = hypothesis_for(model, use_prompt, args.out, transcribe)
            wer, cer = wer_cer(reference, hyp)
            recall, missed = term_recall(terms, hyp)
            print(f"{model:<18}{'on' if use_prompt else 'off':<14}{_pct(wer):>8}{_pct(cer):>8}{_pct(recall):>14}")
            if missed:
                print(f"    missed terms: {', '.join(missed)}")
    if not terms:
        print(f"\nNo terms in {args.terms}: term recall not computed (see eval/README.md).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
