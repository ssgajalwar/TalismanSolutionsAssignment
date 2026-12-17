"""R3: provenance recorded with every note (which models, prompts and audio produced it, and when)."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from pydantic import BaseModel

ASR_PACKAGES = {"mlx": "mlx-whisper", "faster-whisper": "faster-whisper"}


class Provenance(BaseModel):
    asr_backend: str | None = None
    asr_model: str | None = None
    asr_library_version: str | None = None
    asr_backend_fallback: dict[str, str] | None = None  # {"requested", "used", "reason"} when ASR fell back, else None
    audio_sha256: str | None = None  # None when the input was a transcript, not audio
    llm_model_requested: str
    llm_model_returned: str | None = None  # `model` echoed by the API response
    judge_model: str | None = None  # None when the judge was not used
    prompt_sha256: str
    package_version: str
    started_at: str
    finished_at: str


def utc_now_iso() -> str:
    """The single clock helper: current UTC time, ISO-8601 with a +00:00 offset."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """SHA-256 of a file's bytes, read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def library_version(backend: str) -> str | None:
    """Installed version of the ASR package for `backend`, or None if unknown."""
    pkg = ASR_PACKAGES.get(backend)
    if pkg is None:
        return None
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None
