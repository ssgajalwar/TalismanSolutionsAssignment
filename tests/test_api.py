"""API tests with the LLM and transcriber stubbed out."""

import logging
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from medscribe import api
from medscribe.errors import ASRError, InputError, LLMError, SchemaError, TruncatedOutputError
from tests.conftest import make_client, make_settings
from tests.test_validators import FakeJudge

FAKE_NOTE = {
    "encounters": [
        {
            "patient_summary": "45yo male, R knee pain",
            "subjective": [
                {"text": "c/o R knee pain", "source_quote": "pain in his right knee", "basis": "patient_reported"}
            ],
            "objective": [
                {"text": "Pain 7/10", "source_quote": "rates the pain a 7 out of 10", "basis": "clinician_observed"},
                {
                    "text": "X-ray negative for fracture",
                    "source_quote": "X-ray shows no fracture",
                    "basis": "clinician_observed",
                },
            ],
            "assessment": [{"text": "Suspected meniscus tear", "source_quote": "suspect a medial meniscus tear"}],
            "plan": [{"text": "PT x 4 weeks", "source_quote": "physical therapy for 4 weeks"}],
        }
    ]
}

TRANSCRIPT = (
    "He has pain in his right knee. He rates the pain a 7 out of 10. X-ray shows no fracture. "
    "I suspect a medial meniscus tear. Physical therapy for 4 weeks."
)


class FakeLLM(FakeJudge):
    def __init__(self):
        super().__init__({})

    def chat_json(self, messages, model=None, json_schema=None, **kw):
        if json_schema is not None:
            return FAKE_NOTE, {"model": "fake"}
        return super().chat_json(messages, model=model, **kw)


def test_health():
    r = TestClient(api.app).get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_soap_endpoint_moves_pain_score_to_subjective():
    api.app.dependency_overrides[api.llm_dep] = lambda: FakeLLM()
    try:
        r = make_client().post("/soap", json={"transcript": TRANSCRIPT})
    finally:
        api.app.dependency_overrides.clear()
    assert r.status_code == 200, r.text
    enc = r.json()["note"]["encounters"][0]
    assert [o["text"] for o in enc["objective"]] == ["X-ray negative for fracture"]
    assert "Pain 7/10" in [s["text"] for s in enc["subjective"]]
    assert r.json()["validation"]["summary"]["moved_to_subjective"] == 1


def test_transcribe_rejects_bad_file_type():
    r = make_client().post("/transcribe", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 415


# ----------------------------------------------------------------- R1 error envelope, D7/D8 limits, S4 temp files
SECRET = "PATIENT-SECRET-DETAIL"
needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg/ffprobe not installed"
)


@pytest.fixture(autouse=True)
def _clear_overrides(asr_slots):  # asr_slots: /transcribe runs ASR under the shared ASR semaphore
    yield
    api.app.dependency_overrides.clear()


def _client():
    return make_client()  # sends the test API key (see conftest)


def _settings(**kw):
    return make_settings(**kw)


def _assert_envelope(r, status, code):
    assert r.status_code == status, r.text
    body = r.json()
    assert set(body) == {"error"} and set(body["error"]) == {"code", "message", "request_id"}
    assert body["error"]["code"] == code
    assert isinstance(body["error"]["message"], str) and body["error"]["message"]
    assert SECRET not in r.text
    return body["error"]


class RaisingLLM:
    def __init__(self, exc):
        self.exc = exc

    def chat_json(self, *a, **kw):
        raise self.exc


@pytest.mark.parametrize(
    "exc,status,code",
    [
        (LLMError(f"boom {SECRET}", status_code=500), 502, "llm_error"),
        (TruncatedOutputError(f"cut {SECRET}"), 502, "llm_output_truncated"),
        (SchemaError(f"bad {SECRET}"), 502, "llm_schema_mismatch"),
        (RuntimeError(SECRET), 500, "internal_error"),
    ],
)
def test_soap_error_envelope(exc, status, code):
    api.app.dependency_overrides[api.llm_dep] = lambda: RaisingLLM(exc)
    r = _client().post("/soap", json={"transcript": TRANSCRIPT})
    _assert_envelope(r, status, code)


def test_input_error_envelope():
    api.app.dependency_overrides[api.llm_dep] = lambda: FakeLLM()
    r = _client().post("/soap", json={"transcript": "   "})
    _assert_envelope(r, 422, "empty_transcript")


@needs_ffmpeg
def test_asr_error_envelope():
    class Boom:
        def transcribe(self, path, max_seconds=None):
            raise ASRError(f"asr {SECRET}")

    api.app.dependency_overrides[api.transcriber_dep] = lambda: Boom()
    r = _client().post("/transcribe", files={"file": ("a.wav", _tone(), "audio/wav")})
    _assert_envelope(r, 500, "asr_error")


def test_request_validation_error_lists_locations_only():
    r = _client().post("/soap", json={"transcript": SECRET, "use_judge": SECRET})
    err = _assert_envelope(r, 422, "invalid_request")
    assert "use_judge" in err["message"]


def test_unknown_route_uses_envelope():
    _assert_envelope(_client().get("/nope"), 404, "not_found")


def test_request_id_from_header():
    r = _client().get("/nope", headers={"X-Request-ID": "abc-123"})
    assert r.json()["error"]["request_id"] == "abc-123"


def test_pipeline_endpoint_removed():
    assert _client().post("/pipeline", files={"file": ("a.wav", b"x", "audio/wav")}).status_code == 404


def test_soap_response_has_provenance():
    api.app.dependency_overrides[api.llm_dep] = lambda: FakeLLM()
    r = _client().post("/soap", json={"transcript": TRANSCRIPT})
    assert r.status_code == 200, r.text
    assert r.json()["provenance"]["prompt_sha256"]


def test_oversized_transcript_is_422():
    api.app.dependency_overrides[api.settings_dep] = lambda: _settings(max_transcript_chars=50)
    api.app.dependency_overrides[api.llm_dep] = lambda: RaisingLLM(AssertionError("LLM must not be called"))
    r = _client().post("/soap", json={"transcript": "x" * 51})
    _assert_envelope(r, 422, "transcript_too_long")


def _tone(seconds=3) -> bytes:
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc", "-t", str(seconds), "-f", "wav", "-"],
        check=True,
        capture_output=True,
    ).stdout


class StubTranscriber:
    def transcribe(self, path, max_seconds=None):
        from medscribe.transcribe import Segment, Transcript

        assert Path(path).exists()
        return Transcript(
            text="hi",
            segments=[Segment(start=0, end=1, text="hi")],
            backend="stub",
            model="stub",
            audio_duration_s=3.0,
            elapsed_s=0.1,
        )


@needs_ffmpeg
def test_audio_too_long_is_413_and_tempdir_removed(captured_dirs):
    api.app.dependency_overrides[api.settings_dep] = lambda: _settings(max_audio_seconds=1)
    api.app.dependency_overrides[api.transcriber_dep] = lambda: StubTranscriber()
    r = _client().post("/transcribe", files={"file": ("a.wav", _tone(3), "audio/wav")})
    _assert_envelope(r, 413, "audio_too_long")
    assert len(captured_dirs) == 1 and not captured_dirs[0].exists()


@needs_ffmpeg
def test_text_in_mp3_is_415_and_tempdir_removed(captured_dirs):
    api.app.dependency_overrides[api.transcriber_dep] = lambda: RaisingLLM(AssertionError("must not transcribe"))
    r = _client().post("/transcribe", files={"file": ("a.mp3", f"just text {SECRET}".encode(), "audio/mpeg")})
    _assert_envelope(r, 415, "unsupported_media")
    assert len(captured_dirs) == 1 and not captured_dirs[0].exists()


@needs_ffmpeg
def test_transcribe_success_removes_tempdir(captured_dirs):
    api.app.dependency_overrides[api.transcriber_dep] = lambda: StubTranscriber()
    r = _client().post("/transcribe", files={"file": ("a.wav", _tone(3), "audio/wav")})
    assert r.status_code == 200, r.text
    assert r.json()["text"] == "hi"
    assert len(captured_dirs) == 1 and not captured_dirs[0].exists()


def test_upload_over_size_cap_is_413_and_tempdir_removed(captured_dirs, monkeypatch):
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 10)
    r = _client().post("/transcribe", files={"file": ("a.wav", b"x" * 100, "audio/wav")})
    _assert_envelope(r, 413, "file_too_large")
    assert len(captured_dirs) == 1 and not captured_dirs[0].exists()


def test_bad_extension_envelope():
    _assert_envelope(
        _client().post("/transcribe", files={"file": ("n.txt", b"hi", "text/plain")}), 415, "unsupported_media"
    )


def test_tempdir_is_private(monkeypatch, captured_dirs):
    modes = []
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 10)
    real_rmtree = shutil.rmtree
    monkeypatch.setattr(
        api.shutil, "rmtree", lambda p, *a, **k: (modes.append(Path(p).stat().st_mode & 0o777), real_rmtree(p, *a, **k))
    )
    _client().post("/transcribe", files={"file": ("a.wav", b"x" * 100, "audio/wav")})
    assert modes == [0o700]


def test_unexpected_error_never_logs_or_propagates_exception_text(caplog):
    def boom():
        raise RuntimeError(SECRET)

    api.app.dependency_overrides[api.llm_dep] = boom
    caplog.set_level(logging.DEBUG)
    r = make_client().post("/soap", json={"transcript": TRANSCRIPT})  # raise_server_exceptions=True: must not re-raise
    _assert_envelope(r, 500, "internal_error")
    for rec in caplog.records:
        assert SECRET not in rec.getMessage()
        assert rec.exc_info is None and rec.exc_text is None
        assert SECRET not in caplog.handler.format(rec)


def test_transcriber_lock_replaced_by_executor():
    assert not hasattr(api, "_transcriber_lock")


@needs_ffmpeg
def test_transcribe_holds_an_asr_slot(asr_slots):
    held = []

    class Recording(StubTranscriber):
        def transcribe(self, path, max_seconds=None):
            free = asr_slots.acquire(blocking=False)  # asr_workers=1: the only slot is taken by this request
            if free:
                asr_slots.release()
            held.append(not free)
            return super().transcribe(path, max_seconds)

    api.app.dependency_overrides[api.transcriber_dep] = lambda: Recording()
    r = _client().post("/transcribe", files={"file": ("a.wav", _tone(1), "audio/wav")})
    assert r.status_code == 200, r.text
    assert held == [True]
    assert asr_slots.acquire(blocking=False)  # released afterwards
    asr_slots.release()


# ----------------------------------------------------------------- I5: decoded-audio cap
def _fake_ffprobe(monkeypatch, meta):
    import json as _json
    import types

    from medscribe import audio

    monkeypatch.setattr(audio, "_require_ffmpeg", lambda: None)
    monkeypatch.setattr(
        audio.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout=_json.dumps(meta), stderr="")
    )


@pytest.mark.parametrize(
    "meta",
    [
        # audio stream whose sample_rate is null: int(None) -> TypeError
        {
            "format": {"duration": "3.0"},
            "streams": [{"codec_type": "audio", "sample_rate": None, "channels": 1, "codec_name": "x"}],
        },
        # duration NaN / inf: header claims are not a number of seconds
        {
            "format": {"duration": "nan"},
            "streams": [{"codec_type": "audio", "sample_rate": "16000", "channels": 1, "codec_name": "x"}],
        },
        {
            "format": {"duration": "inf"},
            "streams": [{"codec_type": "audio", "sample_rate": "16000", "channels": 1, "codec_name": "x"}],
        },
    ],
)
def test_probe_rejects_incomplete_or_non_finite_metadata(monkeypatch, meta):
    from medscribe.audio import probe

    _fake_ffprobe(monkeypatch, meta)
    with pytest.raises(InputError) as e:
        probe("x.wav")
    assert (e.value.code, e.value.status_code) == ("unsupported_media", 415)


@needs_ffmpeg
def test_load_audio_caps_decoded_length(tmp_path, monkeypatch):
    from medscribe import audio

    clip = tmp_path / "a.wav"
    clip.write_bytes(_tone(3))
    assert 2.9 < len(audio.load_audio(clip, max_seconds=5)) / audio.SAMPLE_RATE < 3.1
    cmds = []
    real_run = audio.subprocess.run
    monkeypatch.setattr(audio.subprocess, "run", lambda cmd, **k: (cmds.append(cmd), real_run(cmd, **k))[1])
    with pytest.raises(InputError) as e:
        audio.load_audio(clip, max_seconds=1)
    assert (e.value.code, e.value.status_code) == ("audio_too_long", 413)
    assert str(e.value) == "Decoded audio is longer than the allowed duration."  # content-free
    cmd = cmds[0]
    assert cmd[cmd.index("-t") + 1] == "2"  # ffmpeg stops decoding at cap + 1 s: a lying header cannot force more


@needs_ffmpeg
def test_api_passes_the_audio_cap_to_the_transcriber():
    seen = []

    class Recording(StubTranscriber):
        def transcribe(self, path, max_seconds=None):
            seen.append(max_seconds)
            return super().transcribe(path, max_seconds)

    api.app.dependency_overrides[api.transcriber_dep] = lambda: Recording()
    api.app.dependency_overrides[api.settings_dep] = lambda: _settings(max_audio_seconds=42)
    assert _client().post("/transcribe", files={"file": ("a.wav", _tone(1), "audio/wav")}).status_code == 200
    assert seen == [42]
