"""R5: graceful degradation is explicit and reported, never silent."""

import logging

import pytest

from medscribe import transcribe as tr
from medscribe.config import Settings
from medscribe.errors import ASRError
from medscribe.soap import transcript_to_soap
from tests.test_api import TRANSCRIPT, FakeLLM


def _settings(**kw):
    return Settings(_env_file=None, openrouter_api_key="k", **kw)


class SpyLLM(FakeLLM):
    def __init__(self):
        super().__init__()
        self.calls = []

    def chat_json(self, messages, *a, **kw):
        self.calls.append(messages)
        return super().chat_json(messages, *a, **kw)


def test_defaults():
    s = _settings()
    assert s.use_judge is True and s.asr_allow_fallback is True


def test_auto_without_mlx_falls_back_and_records(monkeypatch, caplog):
    monkeypatch.setattr(tr, "_mlx_available", lambda: (False, "not Apple Silicon"))
    with caplog.at_level(logging.WARNING, logger="medscribe.transcribe"):
        t = tr.Transcriber(backend="auto")
    assert t.backend == "faster-whisper"
    assert t.backend_fallback == {"requested": "auto", "used": "faster-whisper", "reason": "not Apple Silicon"}
    assert any(r.levelno == logging.WARNING for r in caplog.records)


def test_auto_with_mlx_has_no_fallback(monkeypatch):
    monkeypatch.setattr(tr, "_mlx_available", lambda: (True, ""))
    t = tr.Transcriber(backend="auto")
    assert t.backend == "mlx" and t.backend_fallback is None


def test_explicit_mlx_unavailable_falls_back_when_allowed(monkeypatch):
    monkeypatch.setattr(tr, "_mlx_available", lambda: (False, "mlx_whisper not importable"))
    t = tr.Transcriber(backend="mlx", allow_fallback=True)
    assert t.backend == "faster-whisper" and t.backend_fallback["requested"] == "mlx"


def test_explicit_mlx_unavailable_raises_when_fallback_disallowed(monkeypatch):
    monkeypatch.setattr(tr, "_mlx_available", lambda: (False, "not Apple Silicon"))
    with pytest.raises(ASRError, match="ASR_ALLOW_FALLBACK"):
        tr.Transcriber(backend="mlx", allow_fallback=False)


def test_fallback_recorded_in_transcript_meta_and_provenance(monkeypatch, tmp_path):
    monkeypatch.setattr(tr, "_mlx_available", lambda: (False, "not Apple Silicon"))
    monkeypatch.setattr(tr, "load_audio", lambda p, **kw: [0.0] * 16000)
    monkeypatch.setattr(tr, "sha256_file", lambda p: "ab" * 32)
    t = tr.Transcriber(backend="auto")
    monkeypatch.setattr(t, "_run_faster_whisper", lambda audio: ("hi", [], {}))
    out = t.transcribe(tmp_path / "a.wav")
    fb = {"requested": "auto", "used": "faster-whisper", "reason": "not Apple Silicon"}
    assert out.meta["backend_fallback"] == fb
    r = transcript_to_soap(TRANSCRIPT, settings=_settings(), llm=FakeLLM(), transcript_meta=out.asr_provenance())
    assert r.provenance.asr_backend_fallback == fb


def test_use_judge_false_via_settings_skips_judge():
    llm = SpyLLM()
    r = transcript_to_soap(TRANSCRIPT, settings=_settings(use_judge=False), llm=llm)
    n_generation_only = len(llm.calls)
    assert r.report.judge_used is False
    assert r.report.judge_skipped_reason == "disabled_by_config"
    assert r.provenance.judge_model is None
    assert r.report.to_dict()["summary"]["judge_skipped_reason"] == "disabled_by_config"
    llm2 = SpyLLM()
    transcript_to_soap(TRANSCRIPT, settings=_settings(), llm=llm2, use_judge=False)
    assert len(llm2.calls) == n_generation_only


def test_explicit_flag_wins_and_reason_for_request():
    r = transcript_to_soap(TRANSCRIPT, settings=_settings(), llm=FakeLLM(), use_judge=False)
    assert r.report.judge_skipped_reason == "disabled_by_request"
    r = transcript_to_soap(TRANSCRIPT, settings=_settings(use_judge=False), llm=FakeLLM(), use_judge=True)
    assert r.report.judge_skipped_reason is None
