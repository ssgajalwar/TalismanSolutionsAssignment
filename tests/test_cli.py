"""CLI: help, subcommands with the ASR/LLM stubbed, friendly errors, and `serve` wiring. No network, no models."""

from types import SimpleNamespace
from typing import ClassVar

import pytest

from medscribe import cli
from medscribe.errors import ASRError
from tests.conftest import make_settings


class FakeTranscript:
    text = "Patient reports a headache."
    backend, model, audio_duration_s, elapsed_s, real_time_factor = "faster", "tiny", 3.0, 1.5, 0.5
    segments: ClassVar[list] = []

    def save(self, out_dir, stem="transcript"):
        out_dir.mkdir(parents=True, exist_ok=True)
        raw = out_dir / f"{stem}_raw.txt"
        raw.write_text(self.text, encoding="utf-8")
        return {"raw": raw}

    def asr_provenance(self):
        return {"asr_backend": "faster"}


class FakeTranscriber:
    def __init__(self, **kwargs):
        FakeTranscriber.kwargs = kwargs

    def transcribe(self, audio):
        FakeTranscriber.audio = audio
        return FakeTranscript()


class FakeResult:
    markdown = "# SOAP\nnote"

    def save(self, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        p = out_dir / "soap_note.md"
        p.write_text(self.markdown, encoding="utf-8")
        return {"markdown": p}


@pytest.fixture
def env(tmp_path, monkeypatch):
    settings = make_settings(output_dir=tmp_path / "out", audio_file=tmp_path / "a.mp3")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "configure_logging", lambda *a, **k: None)
    calls = {}

    def fake_soap(text, **kwargs):
        calls.update(text=text, **kwargs)
        return FakeResult()

    monkeypatch.setattr(cli, "transcript_to_soap", fake_soap)
    monkeypatch.setattr(cli, "Transcriber", FakeTranscriber)
    return SimpleNamespace(settings=settings, calls=calls, tmp=tmp_path)


@pytest.mark.parametrize("argv", [[], ["transcribe"], ["soap"], ["run"], ["serve"]])
def test_help_exits_zero(argv, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main([*argv, "--help"])
    assert e.value.code == 0
    assert "usage" in capsys.readouterr().out.lower()


def test_no_subcommand_is_a_usage_error():
    with pytest.raises(SystemExit) as e:
        cli.main([])
    assert e.value.code != 0


def test_soap_writes_outputs(env, capsys):
    t = env.tmp / "t.txt"
    t.write_text("Patient has a cough.", encoding="utf-8")
    assert cli.main(["soap", "--transcript", str(t), "--no-judge"]) == 0
    assert env.calls["text"] == "Patient has a cough."
    assert env.calls["use_judge"] is False
    assert env.calls["transcript_meta"] is None
    assert (env.settings.output_dir / "soap_note.md").exists()
    assert "wrote:" in capsys.readouterr().out


def test_transcribe_writes_outputs(env, capsys):
    assert cli.main(["transcribe", "--stem", "x"]) == 0
    assert (env.settings.output_dir / "x_raw.txt").exists()
    assert FakeTranscriber.kwargs["allow_fallback"] is env.settings.asr_allow_fallback
    assert "backend=faster" in capsys.readouterr().out


def test_run_passes_asr_provenance_to_soap(env):
    assert cli.main(["run"]) == 0
    assert env.calls["transcript_meta"] == {"asr_backend": "faster"}
    assert env.calls["use_judge"] is None
    assert (env.settings.output_dir / "transcript_raw.txt").exists()
    assert (env.settings.output_dir / "soap_note.md").exists()


def test_run_with_transcript_skips_asr(env, monkeypatch):
    monkeypatch.setattr(cli, "Transcriber", lambda **k: pytest.fail("ASR must not run"))
    t = env.tmp / "t.txt"
    t.write_text("x y", encoding="utf-8")
    assert cli.main(["run", "--transcript", str(t)]) == 0


def test_medscribe_error_is_one_friendly_line(env, monkeypatch, capsys):
    class Boom:
        def __init__(self, **k): ...
        def transcribe(self, audio):
            raise ASRError("mlx backend unavailable")

    monkeypatch.setattr(cli, "Transcriber", Boom)
    assert cli.main(["transcribe"]) == 1
    err = capsys.readouterr().err
    assert err.strip() == "error: mlx backend unavailable"


def test_config_error_is_friendly(monkeypatch, capsys):
    from medscribe.config import ConfigError

    def bad():
        raise ConfigError("Invalid configuration:\n  LLM_MODEL: nope")

    monkeypatch.setattr(cli, "get_settings", bad)
    monkeypatch.setattr(cli, "configure_logging", lambda *a, **k: None)
    assert cli.main(["soap", "--transcript", "x"]) == 1
    assert "LLM_MODEL: nope" in capsys.readouterr().err


def test_missing_transcript_file_is_friendly(env, capsys):
    assert cli.main(["soap", "--transcript", str(env.tmp / "missing.txt")]) == 1
    assert capsys.readouterr().err.startswith("error:")


def test_serve_validates_settings_then_runs_uvicorn(env, monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "_run_uvicorn", lambda *a, **k: seen.update(args=a, kwargs=k))
    assert cli.main(["serve", "--host", "0.0.0.0", "--port", "9000", "--workers", "2"]) == 0
    assert seen["args"] == ("medscribe.api:app",)
    assert seen["kwargs"] == {"host": "0.0.0.0", "port": 9000, "workers": 2}


def test_serve_fails_fast_on_invalid_settings(monkeypatch, capsys):
    from medscribe.config import ConfigError

    def bad():
        raise ConfigError("Invalid configuration:\n  X: y")

    monkeypatch.setattr(cli, "get_settings", bad)
    monkeypatch.setattr(cli, "configure_logging", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_run_uvicorn", lambda *a, **k: pytest.fail("must not start"))
    assert cli.main(["serve"]) == 1
