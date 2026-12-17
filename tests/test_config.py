"""Settings validation: invalid environment fails with a message naming the variable."""

import pytest

from medscribe import config
from medscribe.config import ConfigError, Settings, get_settings

ENV_VARS = [
    "AUDIO_FILE",
    "ASR_BACKEND",
    "WHISPER_MODEL",
    "OPENROUTER_API_KEY",
    "OPENROUTER_BASE_URL",
    "OPENROUTER_ZDR",
    "LLM_MODEL",
    "JUDGE_MODEL",
    "OPEN_WEIGHTS_ONLY",
    "LLM_TIMEOUT_S",
    "LLM_MAX_RETRIES",
    "LLM_CONTEXT_TOKENS",
    "MAX_CHUNKS",
    "USE_JUDGE",
    "ASR_ALLOW_FALLBACK",
    "MAX_TRANSCRIPT_CHARS",
    "MAX_AUDIO_SECONDS",
    "JOB_TTL_SECONDS",
    "ASR_WORKERS",
    "WARMUP_ASR",
    "JOB_WORKERS",
    "MAX_PENDING_JOBS",
    "MEDSCRIBE_API_KEYS",
    "MEDSCRIBE_AUTH_DISABLED",
    "RATE_LIMIT_PER_MINUTE",
]


KEY_A, KEY_B = "key-a-0123456789abcdef", "key-b-0123456789abcdef"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(Settings.model_config, "env_file", None)  # never read the real .env


def test_defaults():
    s = get_settings()
    assert s.asr_backend == "auto"
    assert s.llm_timeout_s == 120
    assert s.llm_max_retries == 2
    assert s.judge_model == s.llm_model
    assert s.audio_file == config.PROJECT_ROOT / "data/sample_dictation.mp3"
    assert (s.job_ttl_seconds, s.asr_workers, s.warmup_asr) == (3600, 1, False)
    assert (s.job_workers, s.max_pending_jobs) == (2, 8)
    assert (s.api_keys, s.auth_disabled, s.rate_limit_per_minute) == (frozenset(), False, 30)  # auth required


@pytest.mark.parametrize(
    "var,value",
    [
        ("ASR_BACKEND", "bogus"),
        ("LLM_TIMEOUT_S", "-5"),
        ("LLM_TIMEOUT_S", "0"),
        ("LLM_MAX_RETRIES", "abc"),
        ("LLM_MAX_RETRIES", "-1"),
        ("LLM_MAX_RETRIES", "11"),
        ("LLM_MODEL", "openai/gpt-4o"),
        ("JUDGE_MODEL", "anthropic/claude-3.5-sonnet"),
        ("JOB_TTL_SECONDS", "0"),
        ("ASR_WORKERS", "0"),
        ("JOB_WORKERS", "0"),
        ("MAX_PENDING_JOBS", "0"),
        ("RATE_LIMIT_PER_MINUTE", "0"),
    ],
)
def test_invalid_env_fails_naming_variable(monkeypatch, var, value):
    monkeypatch.setenv(var, value)
    with pytest.raises(ConfigError) as exc:
        get_settings()
    assert var in str(exc.value)


def test_non_open_weight_allowed_when_flag_off(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-4o")
    monkeypatch.setenv("OPEN_WEIGHTS_ONLY", "false")
    assert get_settings().llm_model == "openai/gpt-4o"


def test_empty_values_mean_default(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "deepseek/deepseek-chat")
    monkeypatch.setenv("JUDGE_MODEL", "")
    monkeypatch.setenv("LLM_TIMEOUT_S", "")
    s = get_settings()
    assert s.judge_model == "deepseek/deepseek-chat"
    assert s.llm_timeout_s == 120


def test_explicit_judge_model(monkeypatch):
    monkeypatch.setenv("JUDGE_MODEL", "google/gemma-3-27b-it")
    assert get_settings().judge_model == "google/gemma-3-27b-it"


def test_construction_does_not_create_output_dir(tmp_path):
    out = tmp_path / "outputs"
    Settings(output_dir=out)
    assert not out.exists()


def test_ensure_dirs_creates_output_dir(tmp_path):
    out = tmp_path / "a" / "outputs"
    Settings(output_dir=out).ensure_dirs()
    assert out.is_dir()


def test_api_startup_fails_on_invalid_env(monkeypatch):
    from fastapi.testclient import TestClient

    from medscribe import api

    api.settings_dep.cache_clear()
    monkeypatch.setenv("LLM_MAX_RETRIES", "abc")
    try:
        with pytest.raises(ConfigError, match="LLM_MAX_RETRIES"), TestClient(api.app):
            pass
    finally:
        api.settings_dep.cache_clear()


def test_zdr_read_via_settings(monkeypatch):
    from medscribe.llm import LLMClient

    assert get_settings().openrouter_zdr is False
    assert "zdr" not in LLMClient(Settings(openrouter_api_key="k")).provider_prefs
    monkeypatch.setenv("OPENROUTER_ZDR", "true")
    s = get_settings()
    assert s.openrouter_zdr is True
    assert LLMClient(Settings(openrouter_api_key="k", openrouter_zdr=True)).provider_prefs["zdr"] is True


def test_api_keys_are_comma_separated_set(monkeypatch):
    monkeypatch.setenv("MEDSCRIBE_API_KEYS", f" {KEY_A}, {KEY_B} ,,{KEY_A} ")
    monkeypatch.setenv("MEDSCRIBE_AUTH_DISABLED", "true")
    s = get_settings()
    assert s.api_keys == frozenset({KEY_A, KEY_B})
    assert s.auth_disabled is True
    assert KEY_A not in repr(s)  # keys never appear in a printed Settings


def test_api_keys_by_field_name():
    assert Settings(api_keys={KEY_A}).api_keys == frozenset({KEY_A})


@pytest.mark.parametrize("keys", ["short", f"{KEY_A},fifteen-chars-x"])
def test_short_api_key_is_rejected_naming_the_variable_not_the_key(monkeypatch, keys):
    """M8: any key under 16 characters fails startup; the message names the variable, never the key."""
    monkeypatch.setenv("MEDSCRIBE_API_KEYS", keys)
    with pytest.raises(ConfigError) as exc:
        get_settings()
    msg = str(exc.value)
    assert "MEDSCRIBE_API_KEYS" in msg and "16" in msg
    assert "short" not in msg.replace("shorter", "") and "fifteen-chars-x" not in msg


def test_sixteen_character_key_is_accepted(monkeypatch):
    monkeypatch.setenv("MEDSCRIBE_API_KEYS", "x" * 16)
    assert get_settings().api_keys == frozenset({"x" * 16})
