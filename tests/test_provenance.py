"""R3: provenance in every output (snapshot of keys, hashing helper, clock format)."""

import hashlib
import json
import re

import pytest

from medscribe import prompts
from medscribe.config import Settings
from medscribe.provenance import sha256_file, utc_now_iso
from medscribe.soap import transcript_to_soap
from medscribe.transcribe import Transcript
from tests.test_api import TRANSCRIPT, FakeLLM

PROVENANCE_KEYS = sorted(
    [
        "asr_backend",
        "asr_model",
        "asr_library_version",
        "asr_backend_fallback",
        "audio_sha256",
        "llm_model_requested",
        "llm_model_returned",
        "judge_model",
        "prompt_sha256",
        "package_version",
        "started_at",
        "finished_at",
    ]
)


def _settings():
    return Settings(_env_file=None, openrouter_api_key="k")


def test_sha256_file_matches_hashlib_and_streams(tmp_path):
    p = tmp_path / "a.wav"
    data = b"abc" * 100_000
    p.write_bytes(data)
    assert sha256_file(p, chunk_size=1000) == hashlib.sha256(data).hexdigest()


def test_utc_now_iso_format():
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?(Z|\+00:00)", utc_now_iso())


def test_saved_files_carry_provenance_with_exact_keys(tmp_path):
    s = _settings()
    meta = {"asr_backend": "mlx", "asr_model": "large-v3", "asr_library_version": "0.4", "audio_sha256": "ab" * 32}
    r = transcript_to_soap(TRANSCRIPT, settings=s, llm=FakeLLM(), transcript_meta=meta)
    paths = r.save(tmp_path)
    note = json.loads(paths["json"].read_text())
    report = json.loads(paths["report"].read_text())
    assert sorted(note["provenance"]) == PROVENANCE_KEYS
    assert sorted(report["provenance"]) == PROVENANCE_KEYS
    assert "encounters" in note
    p = note["provenance"]
    assert p["asr_model"] == "large-v3" and p["audio_sha256"] == "ab" * 32
    assert p["llm_model_requested"] == s.llm_model and p["llm_model_returned"] == "fake"
    assert p["judge_model"] == s.judge_model
    assert re.fullmatch(r"[0-9a-f]{64}", p["prompt_sha256"])
    assert p["started_at"] <= p["finished_at"]
    assert r.provenance.prompt_sha256 == p["prompt_sha256"]


@pytest.mark.parametrize("name", ["FEW_SHOT_OUTPUT", "FEW_SHOT_TRANSCRIPT", "SO_JUDGE_SYSTEM_PROMPT", "PROMPT_VERSION"])
def test_prompt_hash_covers_everything_sent_besides_the_data(monkeypatch, name):
    """I6: changing the one-shot example (not just the system prompts) must change prompt_sha256."""
    before = prompts.prompt_sha256()
    monkeypatch.setattr(prompts, name, getattr(prompts, name) + " changed")
    assert prompts.prompt_sha256() != before


def test_transcript_only_has_null_asr_fields_and_no_judge_model():
    r = transcript_to_soap(TRANSCRIPT, settings=_settings(), llm=FakeLLM(), use_judge=False)
    p = r.provenance
    assert p.audio_sha256 is None and p.asr_model is None and p.judge_model is None


def test_transcript_exposes_asr_provenance():
    t = Transcript(
        text="x",
        segments=[],
        backend="mlx",
        model="large-v3",
        audio_duration_s=1.0,
        elapsed_s=1.0,
        meta={"audio_sha256": "ff" * 32, "asr_library_version": "1.2"},
    )
    assert t.asr_provenance() == {
        "asr_backend": "mlx",
        "asr_model": "large-v3",
        "asr_library_version": "1.2",
        "audio_sha256": "ff" * 32,
        "asr_backend_fallback": None,
    }
