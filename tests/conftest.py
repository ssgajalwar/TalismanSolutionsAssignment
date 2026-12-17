"""Shared API fixtures: settings with a test API key, a fresh rate limiter, a fake clock, a per-test job runner
(shut down afterwards), ASR slots, a temp-dir spy, and root-logger isolation."""

import logging
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from medscribe import api
from medscribe.config import Settings

TEST_API_KEY = "test-key-0123456789abcdef"


def make_settings(**overrides) -> Settings:
    """Test settings: never read `.env`; auth stays ON with one known key; a rate limit no functional test reaches."""
    values = {"openrouter_api_key": "k", "api_keys": frozenset({TEST_API_KEY}), "rate_limit_per_minute": 100_000}
    return Settings(_env_file=None, **{**values, **overrides})


def make_client(**kw) -> TestClient:
    """A TestClient that sends the test API key on every request."""
    return TestClient(api.app, headers={"X-API-Key": TEST_API_KEY}, **kw)


class FakeClock:
    def __init__(self, now: float = 1_800_000_000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture(autouse=True)
def _api_auth():
    """Every test runs with auth required and TEST_API_KEY configured (tests may override settings_dep with
    `make_settings(...)`), and with its own rate limiter so counts never leak between tests."""
    limiter = api.RateLimiter()
    api.app.dependency_overrides[api.settings_dep] = lambda: make_settings()
    api.app.dependency_overrides[api.rate_limiter_dep] = lambda: limiter
    yield
    api.app.dependency_overrides.pop(api.settings_dep, None)
    api.app.dependency_overrides.pop(api.rate_limiter_dep, None)


@pytest.fixture(autouse=True)
def _restore_root_logger():
    """The app lifespan calls configure_logging(); undo it so no handler outlives the test."""
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def job_settings(request):
    """Settings for the runner and ASR slots; parametrize indirectly with a dict of overrides."""
    return make_settings(job_ttl_seconds=60, **getattr(request, "param", {}))


@pytest.fixture
def asr_slots(job_settings):
    slots = api.make_asr_slots(job_settings)
    api.app.dependency_overrides[api.asr_slots_dep] = lambda: slots
    yield slots
    api.app.dependency_overrides.pop(api.asr_slots_dep, None)


@pytest.fixture
def job_runner(job_settings, asr_slots, clock):
    """The app's job runner, built like the lifespan builds it, with a fake clock; never leaves threads running."""
    runner = api.make_job_runner(job_settings, clock=clock)
    api.app.dependency_overrides[api.job_runner_dep] = lambda: runner
    yield runner
    runner.shutdown()
    api.app.dependency_overrides.pop(api.job_runner_dep, None)


@pytest.fixture
def captured_dirs(monkeypatch):
    made = []
    real = tempfile.mkdtemp

    def spy(*a, **kw):
        d = real(*a, **kw)
        made.append(Path(d))
        return d

    monkeypatch.setattr(api.tempfile, "mkdtemp", spy)
    return made
