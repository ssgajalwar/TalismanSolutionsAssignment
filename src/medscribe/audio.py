"""Audio loading helpers.

Whisper models expect 16 kHz mono float32 PCM. We decode with ffmpeg (handles mp3/m4a/wav/...)
so every backend receives identical input.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from .errors import InputError

SAMPLE_RATE = 16_000


def _require_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise RuntimeError("ffmpeg/ffprobe not found on PATH. Install it (e.g. `brew install ffmpeg`).")


def probe(path: str | Path) -> dict[str, Any]:
    """Return basic metadata (duration, sample rate, channels, codec) for an audio file.

    Raises InputError (HTTP 415, "unsupported_media") if the file is not decodable audio.
    """
    _require_ffmpeg()
    bad = InputError("File is not decodable audio.", code="unsupported_media", status_code=415)
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        meta = json.loads(out.stdout)
        stream = next(s for s in meta["streams"] if s.get("codec_type") == "audio")
        duration = float(meta["format"]["duration"])
        if not math.isfinite(duration):  # "nan"/"inf" parse as floats and would slip past a `>` length check
            raise ValueError("non-finite duration")
        return {
            "path": str(path),
            "duration_s": round(duration, 2),
            "sample_rate": int(stream["sample_rate"]),
            "channels": int(stream["channels"]),
            "codec": stream["codec_name"],
        }
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError, TypeError, KeyError, StopIteration):
        raise bad from None  # ffprobe stderr can echo file content; never chain it


def load_audio(path: str | Path, sr: int = SAMPLE_RATE, max_seconds: float | None = None) -> np.ndarray:
    """Decode any audio file to a mono float32 array in [-1, 1] at `sr` Hz.

    With `max_seconds`, ffmpeg stops decoding at `max_seconds + 1` s and a longer result raises InputError 413
    "audio_too_long". This is the real cap: `probe` reads the container's declared duration, which a crafted file
    can understate, so decoded memory is bounded here rather than by the header.
    """
    _require_ffmpeg()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(path),
        "-f",
        "s16le",
        "-ac",
        "1",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sr),
    ]
    if max_seconds is not None:
        cmd += ["-t", f"{max_seconds + 1:g}"]
    cmd.append("-")
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    audio = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    if max_seconds is not None and len(audio) / sr > max_seconds:
        raise InputError("Decoded audio is longer than the allowed duration.", code="audio_too_long", status_code=413)
    return audio
