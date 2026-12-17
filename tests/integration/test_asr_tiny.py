"""Real ASR on a 10-second clip with faster-whisper `tiny` (downloads ~75 MB on first run). Run: `make integration`."""

import shutil
import subprocess
from pathlib import Path

import pytest

from medscribe.transcribe import Transcriber

SAMPLE = Path(__file__).resolve().parents[2] / "data" / "sample_dictation.mp3"

pytestmark = pytest.mark.integration


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_tiny_transcribes_a_ten_second_clip(tmp_path):
    clip = tmp_path / "clip.wav"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(SAMPLE), "-t", "10", "-ar", "16000", "-ac", "1", str(clip)],
        check=True,
    )
    t = Transcriber(model="tiny", backend="faster-whisper", allow_fallback=False).transcribe(clip)
    assert t.text.strip()
    assert t.audio_duration_s == pytest.approx(10, abs=0.5)
    assert (t.backend, t.model) == ("faster-whisper", "tiny")
