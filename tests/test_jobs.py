"""D6 async jobs, S4 job expiry + job temp files, P2 readiness. No Whisper, no network."""

import logging
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from medscribe import api
from medscribe.errors import ASRError, InputError, LLMError, QueueFullError
from medscribe.jobs import InMemoryJobStore, JobRunner, JobStore
from medscribe.transcribe import Segment, Transcript
from tests.test_api import (
    SECRET,
    TRANSCRIPT,
    FakeLLM,
    RaisingLLM,
    _assert_envelope,
    _client,
    _settings,
    _tone,
    needs_ffmpeg,
)


@pytest.fixture(autouse=True)
def _clear_overrides():
    yield
    api.app.dependency_overrides.clear()


def _wait_until(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if value := predicate():
            return value
        time.sleep(0.01)
    raise AssertionError("condition not met before the deadline")


# ----------------------------------------------------------------- store
def test_store_create_get_update(clock):
    store = InMemoryJobStore(ttl_seconds=10, clock=clock)
    assert isinstance(store, JobStore)
    job = store.create()
    assert len(job.id) == 32 and int(job.id, 16) >= 0  # uuid4 hex
    assert (job.status, job.result, job.error, job.expires_at) == ("queued", None, None, None)
    assert job.created_at == job.updated_at == clock.now
    assert store.get(job.id) == job

    clock.advance(1)
    running = store.update(job.id, status="running")
    assert running.status == "running" and running.updated_at == clock.now and running.expires_at is None
    done = store.update(job.id, status="succeeded", result={"x": 1})
    assert done.result == {"x": 1} and done.expires_at == clock.now + 10
    assert store.update("nope", status="running") is None
    assert store.get("nope") is None


def test_store_expires_finished_jobs_only(clock):
    store = InMemoryJobStore(ttl_seconds=10, clock=clock)
    finished = store.create()
    store.update(finished.id, status="failed", error={"code": "c", "message": "m"})
    running = store.create()
    store.update(running.id, status="running")
    clock.advance(9.9)
    assert store.get(finished.id) is not None
    clock.advance(0.2)
    assert store.get(finished.id) is None  # expired -> gone
    assert store.get(running.id) is not None  # unfinished jobs never expire
    assert store.purge_expired() == 0


def test_store_purges_lazily_on_create(clock):
    store = InMemoryJobStore(ttl_seconds=1, clock=clock)
    old = store.create()
    store.update(old.id, status="succeeded", result={})
    clock.advance(2)
    store.create()
    assert old.id not in store._jobs


def test_store_counts_active_and_caps_create(clock):
    store = InMemoryJobStore(ttl_seconds=10, clock=clock)
    a, b = store.create(max_active=2), store.create(max_active=2)
    assert store.count_active() == 2
    assert store.create(max_active=2) is None  # full: nothing created
    assert len(store._jobs) == 2
    store.update(a.id, status="running")
    assert store.count_active() == 2
    store.update(b.id, status="failed", error={"code": "c", "message": "m"})
    assert store.count_active() == 1 and store.create(max_active=2) is not None


def test_store_is_thread_safe(clock):
    store = InMemoryJobStore(ttl_seconds=10, clock=clock)
    ids = []

    def work():
        for _ in range(200):
            job = store.create()
            store.update(job.id, status="succeeded", result={})
            ids.append(job.id)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(set(ids)) == 1600 and all(store.get(i).status == "succeeded" for i in ids)


# ----------------------------------------------------------------- runner
def _describe(exc):
    return "described", "safe message"


@pytest.fixture
def runner(clock):
    r = JobRunner(InMemoryJobStore(ttl_seconds=10, clock=clock), max_workers=1, describe_error=_describe)
    yield r
    r.shutdown()


def _finished(runner, job_id):
    return _wait_until(lambda: (j := runner.store.get(job_id)) and j.status in ("succeeded", "failed") and j)


def test_runner_success_runs_cleanup(runner):
    cleaned = []
    job = runner.submit(lambda: {"ok": True}, cleanup=lambda: cleaned.append(1))
    done = _finished(runner, job.id)
    assert done.status == "succeeded" and done.result == {"ok": True} and cleaned == [1]


@pytest.mark.parametrize(
    "exc,code,message",
    [
        (ASRError(SECRET), "described", "safe message"),
        (RuntimeError(SECRET), "internal_error", "Internal server error."),
    ],
)
def test_runner_failure_is_safe(runner, caplog, exc, code, message):
    caplog.set_level(logging.DEBUG)
    cleaned = []

    def work():
        raise exc

    job = runner.submit(work, cleanup=lambda: cleaned.append(1))
    done = _finished(runner, job.id)
    assert done.status == "failed" and done.error == {"code": code, "message": message} and cleaned == [1]
    for rec in caplog.records:
        assert SECRET not in caplog.handler.format(rec) and rec.exc_info is None


def test_runner_submit_failure_cleans_up_and_fails_job(runner):
    runner.shutdown()
    cleaned = []
    with pytest.raises(RuntimeError):
        runner.submit(lambda: {}, cleanup=lambda: cleaned.append(1))
    assert cleaned == [1]
    [job] = runner.store._jobs.values()
    assert job.status == "failed" and job.error["code"] == "internal_error"


def test_runner_refuses_when_full_and_cleans_up(runner):
    gate = threading.Event()
    runner.submit(lambda: gate.wait(5) and {}, max_active=1)
    cleaned = []
    with pytest.raises(QueueFullError):
        runner.submit(lambda: {}, cleanup=lambda: cleaned.append(1), max_active=1)
    assert cleaned == [1] and len(runner.store._jobs) == 1
    gate.set()


def test_runner_shutdown_cleans_up_cancelled_jobs(runner):
    gate = threading.Event()
    cleaned = []
    first = runner.submit(lambda: gate.wait(5) and {}, cleanup=lambda: cleaned.append("first"))
    _wait_until(lambda: runner.store.get(first.id).status == "running")
    runner.submit(lambda: {}, cleanup=lambda: cleaned.append("queued"))
    runner.shutdown(wait=False)
    assert cleaned == ["queued"]
    gate.set()
    runner.shutdown()
    assert cleaned == ["queued", "first"]


# ----------------------------------------------------------------- POST /jobs, GET /jobs/{id}
class StubTranscriber:
    def __init__(self, delay=0.0, exc=None):
        self.delay, self.exc = delay, exc

    def transcribe(self, path, max_seconds=None):
        assert Path(path).exists()  # the job's temp dir outlives the upload request
        time.sleep(self.delay)
        if self.exc:
            raise self.exc
        return Transcript(
            text=TRANSCRIPT,
            segments=[Segment(start=0, end=1, text=TRANSCRIPT)],
            backend="stub",
            model="stub-large",
            audio_duration_s=3.0,
            elapsed_s=0.1,
            meta={
                "audio_sha256": "a" * 64,
                "asr_library_version": "9.9",
                "backend_fallback": {"requested": "mlx", "used": "faster-whisper", "reason": "test"},
            },
        )


def _use(transcriber=None, llm=None, **settings):
    api.app.dependency_overrides[api.transcriber_dep] = lambda: transcriber or StubTranscriber()
    api.app.dependency_overrides[api.llm_dep] = lambda: llm or FakeLLM()
    api.app.dependency_overrides[api.settings_dep] = lambda: _settings(**settings)


def _submit(client, seconds=1, **data):
    return client.post("/jobs", files={"file": ("a.wav", _tone(seconds), "audio/wav")}, data=data)


def _poll(client, job_id):
    def done():
        r = client.get(f"/jobs/{job_id}")
        assert r.status_code == 200, r.text
        return r.json() if r.json()["status"] in ("succeeded", "failed") else None

    return _wait_until(done)


@needs_ffmpeg
def test_submit_returns_202_fast_then_poll_gives_result(job_runner, captured_dirs):
    _use(transcriber=StubTranscriber(delay=1.5))
    client = _client()
    started = time.perf_counter()
    r = _submit(client)
    elapsed = time.perf_counter() - started
    assert r.status_code == 202, r.text
    assert elapsed < 1.0
    body = r.json()
    assert set(body) == {"job_id", "status", "status_url"}
    assert body["status"] == "queued" and body["status_url"] == f"/jobs/{body['job_id']}"

    job = _poll(client, body["job_id"])
    assert job["status"] == "succeeded", job
    assert set(job) == {"job_id", "status", "created_at", "updated_at", "result"}
    assert job["result"]["transcript"]["text"] == TRANSCRIPT
    soap = job["result"]["soap"]
    assert soap["note"]["encounters"][0]["plan"]
    assert soap["markdown"] and soap["validation"]["summary"]
    prov = soap["provenance"]
    assert prov["audio_sha256"] == "a" * 64 and prov["asr_model"] == "stub-large"
    assert prov["asr_backend"] == "stub" and prov["asr_library_version"] == "9.9"
    assert prov["asr_backend_fallback"]["used"] == "faster-whisper"
    assert len(captured_dirs) == 1 and not captured_dirs[0].exists()


@needs_ffmpeg
def test_use_judge_flag_is_passed(job_runner):
    _use()
    client = _client()
    job = _poll(client, _submit(client, use_judge="false").json()["job_id"])
    assert job["result"]["soap"]["validation"]["summary"]["judge_skipped_reason"] == "disabled_by_request"


@needs_ffmpeg
@pytest.mark.parametrize(
    "transcriber,llm,code",
    [
        (StubTranscriber(exc=ASRError(f"asr {SECRET}")), None, "asr_error"),
        (StubTranscriber(exc=RuntimeError(SECRET)), None, "internal_error"),
        (None, RaisingLLM(LLMError(f"llm {SECRET}", status_code=500)), "llm_error"),
        (StubTranscriber(exc=InputError("Transcript is empty.", code="empty_transcript")), None, "empty_transcript"),
    ],
)
def test_failed_job_has_safe_error(job_runner, captured_dirs, caplog, transcriber, llm, code):
    caplog.set_level(logging.DEBUG)
    _use(transcriber=transcriber, llm=llm)
    client = _client()
    job = _poll(client, _submit(client).json()["job_id"])
    assert job["status"] == "failed"
    assert set(job) == {"job_id", "status", "created_at", "updated_at", "error"}
    assert set(job["error"]) == {"code", "message"} and job["error"]["code"] == code
    assert SECRET not in str(job)
    for rec in caplog.records:
        assert SECRET not in caplog.handler.format(rec) and rec.exc_info is None
    assert len(captured_dirs) == 1 and not captured_dirs[0].exists()


@needs_ffmpeg
def test_expired_job_is_404(job_runner, clock):
    _use()
    client = _client()
    job_id = _submit(client).json()["job_id"]
    assert _poll(client, job_id)["status"] == "succeeded"
    clock.advance(61)  # job_ttl_seconds=60 in the job_runner fixture
    _assert_envelope(client.get(f"/jobs/{job_id}"), 404, "job_not_found")


KEY_A, KEY_B = "key-a-0123456789abcdef", "key-b-0123456789abcdef"


@needs_ffmpeg
def test_job_is_owner_scoped(job_runner):
    """I1: a job is visible only to the API key that submitted it; another key gets the same 404 as an unknown id."""
    import hashlib

    _use(api_keys=frozenset({KEY_A, KEY_B}))
    a = TestClient(api.app, headers={"X-API-Key": KEY_A})
    b = TestClient(api.app, headers={"X-API-Key": KEY_B})
    job_id = _submit(a).json()["job_id"]
    assert _poll(a, job_id)["status"] == "succeeded"
    _assert_envelope(b.get(f"/jobs/{job_id}"), 404, "job_not_found")
    stored = job_runner.store.get(job_id)
    assert stored.owner == hashlib.sha256(KEY_A.encode()).hexdigest()  # the key itself is never stored
    assert "owner" not in a.get(f"/jobs/{job_id}").json()


@needs_ffmpeg
def test_job_owner_is_anonymous_when_auth_disabled(job_runner):
    import hashlib

    _use(api_keys=frozenset(), auth_disabled=True)
    client = TestClient(api.app)
    job_id = _submit(client).json()["job_id"]
    assert _poll(client, job_id)["status"] == "succeeded"
    assert job_runner.store.get(job_id).owner == hashlib.sha256(b"anonymous").hexdigest()


def test_job_routes_count_one_request_against_the_rate_limit(job_runner):
    """require_api_key is both the router dependency and the owner source: FastAPI must run it once per request."""
    _use(rate_limit_per_minute=2)
    client = _client()
    for _ in range(2):
        _assert_envelope(client.get("/jobs/nope"), 404, "job_not_found")
    _assert_envelope(client.get("/jobs/nope"), 429, "rate_limited")


def test_unknown_job_is_404(job_runner):
    _assert_envelope(_client().get("/jobs/does-not-exist"), 404, "job_not_found")


def test_job_upload_validation_is_synchronous(job_runner, captured_dirs):
    _use()
    r = _client().post("/jobs", files={"file": ("n.txt", b"hi", "text/plain")})
    _assert_envelope(r, 415, "unsupported_media")
    assert job_runner.store._jobs == {}


@needs_ffmpeg
def test_job_audio_too_long_is_413_and_tempdir_removed(job_runner, captured_dirs):
    _use()
    api.app.dependency_overrides[api.settings_dep] = lambda: _settings(max_audio_seconds=1)
    _assert_envelope(_submit(_client(), seconds=3), 413, "audio_too_long")
    assert len(captured_dirs) == 1 and not captured_dirs[0].exists()
    assert job_runner.store._jobs == {}


@needs_ffmpeg
def test_submit_failure_removes_tempdir(job_runner, captured_dirs):
    _use()
    job_runner.shutdown()  # executor.submit now raises
    _assert_envelope(_submit(_client()), 500, "internal_error")
    assert len(captured_dirs) == 1 and not captured_dirs[0].exists()


# ----------------------------------------------------------------- backpressure and ASR concurrency
class GatedTranscriber(StubTranscriber):
    """Blocks in ASR until `gate` is set; tracks the peak number of concurrent transcriptions."""

    def __init__(self, gate=None, delay=0.0):
        super().__init__(delay=delay)
        self.gate, self.active, self.peak, self.calls = gate, 0, 0, 0
        self._lock = threading.Lock()

    def transcribe(self, path, max_seconds=None):
        with self._lock:
            self.active += 1
            self.calls += 1
            self.peak = max(self.peak, self.active)
        try:
            if self.gate:
                assert self.gate.wait(5)
            return super().transcribe(path, max_seconds)
        finally:
            with self._lock:
                self.active -= 1


class GatedLLM(FakeLLM):
    """Blocks in the SOAP (LLM) step until `gate` is set."""

    def __init__(self, gate):
        super().__init__()
        self.gate, self.entered = gate, threading.Event()

    def chat_json(self, *a, **kw):
        self.entered.set()
        assert self.gate.wait(5)
        return super().chat_json(*a, **kw)


@needs_ffmpeg
def test_queue_full_is_503_before_saving_upload(job_runner, captured_dirs):
    gate = threading.Event()
    _use(transcriber=GatedTranscriber(gate), max_pending_jobs=1)
    client = _client()
    try:
        assert _submit(client).status_code == 202
        r = _submit(client)
        _assert_envelope(r, 503, "queue_full")
        assert int(r.headers["Retry-After"]) > 0
        assert len(captured_dirs) == 1  # the refused upload was never written to disk
    finally:
        gate.set()


@needs_ffmpeg
def test_queue_full_at_submit_removes_saved_upload(job_runner, captured_dirs, monkeypatch):
    gate = threading.Event()
    _use(transcriber=GatedTranscriber(gate), max_pending_jobs=1)
    client = _client()
    try:
        assert _submit(client).status_code == 202
        monkeypatch.setattr(job_runner.store, "count_active", lambda: 0)  # pre-check passes (lost race)
        _assert_envelope(_submit(client), 503, "queue_full")
        assert len(captured_dirs) == 2 and not captured_dirs[1].exists()
        assert len(job_runner.store._jobs) == 1
    finally:
        gate.set()


@needs_ffmpeg
@pytest.mark.parametrize("job_settings", [{"job_workers": 2, "asr_workers": 1}], indirect=True)
def test_transcribe_completes_while_a_job_waits_on_the_llm(job_runner):
    gate = threading.Event()
    llm = GatedLLM(gate)
    _use(llm=llm)
    client = _client()
    try:
        job_id = _submit(client).json()["job_id"]
        assert llm.entered.wait(5)  # the job finished ASR and is stuck in its LLM step
        r = client.post("/transcribe", files={"file": ("a.wav", _tone(1), "audio/wav")})
        assert r.status_code == 200, r.text
        assert client.get(f"/jobs/{job_id}").json()["status"] == "running"
    finally:
        gate.set()
    assert _poll(client, job_id)["status"] == "succeeded"


@needs_ffmpeg
@pytest.mark.parametrize(
    "job_settings", [{"job_workers": 4, "asr_workers": 1}, {"job_workers": 4, "asr_workers": 2}], indirect=True
)
def test_asr_concurrency_never_exceeds_asr_workers(job_runner, job_settings):
    transcriber = GatedTranscriber(delay=0.1)
    _use(transcriber=transcriber)
    client = _client()
    ids = [_submit(client).json()["job_id"] for _ in range(4)]
    sync = threading.Thread(target=lambda: client.post("/transcribe", files={"file": ("a.wav", _tone(1), "audio/wav")}))
    sync.start()
    sync.join(10)
    assert all(_poll(client, i)["status"] == "succeeded" for i in ids)
    assert transcriber.calls == 5 and transcriber.peak <= job_settings.asr_workers


# ----------------------------------------------------------------- /ready and /health
def _ready(asr: dict, llm: bool):
    api.app.dependency_overrides[api.asr_ready_dep] = lambda: asr
    api.app.dependency_overrides[api.llm_ready_dep] = lambda: llm
    return TestClient(api.app).get("/ready")


LAZY, WARM, COLD = {"ok": True, "mode": "lazy"}, {"ok": True, "mode": "warmup"}, {"ok": False, "mode": "warmup"}


@pytest.mark.parametrize("asr", [LAZY, WARM])
def test_ready_when_both_checks_pass(asr):
    r = _ready(asr, True)
    assert r.status_code == 200
    assert r.json() == {"status": "ready", "checks": {"asr_model": {"ok": True}, "llm_endpoint": {"ok": True}}}


@pytest.mark.parametrize("asr,llm", [(COLD, True), (LAZY, False), (COLD, False)])
def test_not_ready_is_503_with_checks(asr, llm):
    r = _ready(asr, llm)
    assert r.status_code == 503
    body = r.json()
    assert set(body) == {"error", "checks"} and body["error"]["code"] == "not_ready"
    assert body["checks"] == {"asr_model": {"ok": asr["ok"]}, "llm_endpoint": {"ok": llm}}  # pass/fail only


@pytest.mark.parametrize("warmup,loaded,expected", [(False, False, LAZY), (True, False, COLD), (True, True, WARM)])
def test_asr_ready_dep_modes(monkeypatch, warmup, loaded, expected):
    event = threading.Event()
    if loaded:
        event.set()
    monkeypatch.setattr(api, "_asr_loaded", event)
    assert api.asr_ready_dep(_settings(warmup_asr=warmup)) == expected


def test_health_makes_no_external_calls(monkeypatch):
    def forbidden(*a, **kw):
        raise AssertionError("liveness must not call out")

    monkeypatch.setattr(api, "LLMClient", forbidden)
    monkeypatch.setattr(api, "_transcriber", forbidden)
    assert TestClient(api.app).get("/health").status_code == 200


class _FakeModels:
    def __init__(self, exc=None):
        self.exc, self.options = exc, None

    def with_options(self, **options):
        self.options = options
        return self

    @property
    def models(self):
        return self

    def list(self):
        if self.exc:
            raise self.exc
        return []


@pytest.mark.parametrize("exc,expected", [(None, True), (ConnectionError(SECRET), False)])
def test_llm_ready_dep_lists_models_with_short_timeout(monkeypatch, caplog, exc, expected):
    fake = _FakeModels(exc)
    monkeypatch.setattr(api, "LLMClient", lambda settings: type("C", (), {"client": fake})())
    caplog.set_level(logging.DEBUG)
    assert api.llm_ready_dep(_settings()) is expected
    assert fake.options == {"timeout": api.READY_TIMEOUT_S, "max_retries": 0}
    assert SECRET not in caplog.text


def test_llm_not_ready_without_api_key():
    assert api.llm_ready_dep(_settings().model_copy(update={"openrouter_api_key": ""})) is False


@pytest.mark.parametrize("warmup", [True, False])
def test_lifespan_readiness(monkeypatch, warmup):
    warmed = []
    gate = threading.Event()

    class Warm:
        def warm_up(self):
            assert gate.wait(5)
            warmed.append(threading.current_thread().name)

    settings = _settings(warmup_asr=warmup)
    api.app.dependency_overrides[api.settings_dep] = lambda: settings  # for request-time dependencies
    monkeypatch.setattr(api, "settings_dep", lambda: settings)  # for the lifespan
    monkeypatch.setattr(api, "_transcriber", lambda *a, **kw: Warm())
    monkeypatch.setattr(api, "_asr_loaded", threading.Event())
    api.app.dependency_overrides[api.llm_ready_dep] = lambda: True
    with TestClient(api.app) as client:
        r = client.get("/ready")
        if warmup:
            assert r.status_code == 503 and r.json()["checks"]["asr_model"] == {"ok": False}  # not loaded yet
            gate.set()
            _wait_until(lambda: client.get("/ready").status_code == 200)
            assert client.get("/ready").json()["checks"]["asr_model"] == {"ok": True}
            assert len(warmed) == 1 and warmed[0].startswith("medscribe-job")
        else:
            assert r.status_code == 200 and r.json()["checks"]["asr_model"] == {"ok": True}
            assert warmed == []


@needs_ffmpeg
def test_job_worker_passes_the_audio_cap(job_runner):
    seen = []

    class Recording(StubTranscriber):
        def transcribe(self, path, max_seconds=None):
            seen.append(max_seconds)
            return super().transcribe(path, max_seconds)

    _use(transcriber=Recording(), max_audio_seconds=42)
    client = _client()
    assert _poll(client, _submit(client).json()["job_id"])["status"] == "succeeded"
    assert seen == [42]
