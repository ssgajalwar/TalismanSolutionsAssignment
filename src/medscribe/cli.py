"""`medscribe` command line: transcribe | soap | run | serve."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from .config import ConfigError, Settings, get_settings
from .errors import MedScribeError
from .logging_setup import configure_logging
from .soap import transcript_to_soap
from .transcribe import Transcriber, Transcript, find_repetitions


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="medscribe", description="Dictation audio to a validated SOAP note.")
    sub = p.add_subparsers(dest="command", required=True, metavar="{transcribe,soap,run,serve}")

    t = sub.add_parser("transcribe", help="transcribe an audio file to outputs/<stem>_raw.txt + _segments.json")
    t.add_argument("--audio", help="audio file (default: AUDIO_FILE setting)")
    t.add_argument("--model", help="Whisper model (default: WHISPER_MODEL setting)")
    t.add_argument("--backend", help="ASR backend (default: ASR_BACKEND setting)")
    t.add_argument("--stem", default="transcript", help="output file stem (default: transcript)")

    s = sub.add_parser("soap", help="generate a validated SOAP note from a transcript file")
    s.add_argument("--transcript", required=True, help="transcript text file")
    s.add_argument("--no-judge", action="store_true", help="rules-only S/O check (skip the LLM judge)")

    r = sub.add_parser("run", help="transcribe (or reuse a transcript), then generate the SOAP note")
    r.add_argument("--audio", help="audio file (default: AUDIO_FILE setting)")
    r.add_argument("--transcript", help="use this transcript file instead of running ASR")
    r.add_argument("--no-judge", action="store_true", help="rules-only S/O check (skip the LLM judge)")

    v = sub.add_parser("serve", help="run the FastAPI service with uvicorn")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8000)
    v.add_argument("--workers", type=int, default=1)
    return p


def _transcribe(
    settings: Settings,
    audio: str | None,
    model: str | None = None,
    backend: str | None = None,
    stem: str = "transcript",
) -> tuple[Transcript, dict[str, Path]]:
    t = Transcriber(
        model=model or settings.whisper_model,
        backend=backend or settings.asr_backend,
        allow_fallback=settings.asr_allow_fallback,
    ).transcribe(audio or str(settings.audio_file))
    return t, t.save(settings.output_dir, stem=stem)


def _soap(settings: Settings, text: str, no_judge: bool, meta: dict[str, Any] | None = None) -> None:
    result = transcript_to_soap(text, settings=settings, use_judge=False if no_judge else None, transcript_meta=meta)
    paths = result.save(settings.output_dir)
    print(result.markdown)
    print("wrote:", *paths.values())


def _run_uvicorn(*args: Any, **kwargs: Any) -> None:
    import uvicorn  # the `api` extra

    uvicorn.run(*args, **kwargs)


def _dispatch(a: argparse.Namespace) -> None:
    settings = get_settings()  # also validates configuration before `serve` starts, like the API lifespan
    if a.command == "transcribe":
        t, paths = _transcribe(settings, a.audio, a.model, a.backend, a.stem)
        print(
            f"backend={t.backend} model={t.model} audio={t.audio_duration_s}s "
            f"elapsed={t.elapsed_s}s RTF={t.real_time_factor}"
        )
        print("repetitions:", find_repetitions(t))
        print("wrote:", *paths.values())
    elif a.command == "soap":
        _soap(settings, Path(a.transcript).read_text(encoding="utf-8"), a.no_judge)
    elif a.command == "run":
        meta = None
        if a.transcript:
            text = Path(a.transcript).read_text(encoding="utf-8")
        else:
            t, _ = _transcribe(settings, a.audio)
            text, meta = t.text, t.asr_provenance()
            print(f"Transcribed {t.audio_duration_s}s in {t.elapsed_s}s ({t.backend}/{t.model})")
        _soap(settings, text, a.no_judge, meta)
    else:  # serve
        _run_uvicorn("medscribe.api:app", host=a.host, port=a.port, workers=a.workers)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    configure_logging()
    try:
        _dispatch(args)
    except (MedScribeError, ConfigError, OSError) as exc:  # messages are PHI-free; no traceback for users
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
