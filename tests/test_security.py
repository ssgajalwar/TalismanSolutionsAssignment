"""S1 API-key auth + per-key rate limiting, S2 request ids + JSON logs + stage latency, request-body size guard.

No network, no Whisper: the LLM and transcriber are stubbed.
"""

import io
import json
import logging
import re
import threading

import pytest
from fastapi.responses import JSONResponse

from medscribe import api
from medscribe.errors import MedScribeError
from medscribe.logging_setup import JsonFormatter, configure_logging, request_id_var
from tests.conftest import TEST_API_KEY, make_client, make_settings
from tests.test_api import (
    SECRET,
    TRANSCRIPT,
    FakeLLM,
    RaisingLLM,
    StubTranscriber,
    _assert_envelope,
    _tone,
    needs_ffmpeg,
)
from tests.test_jobs import _poll, _submit, _use

OTHER_KEY = "second-key-fedcba9876543210"
BASE_KEYS = {"ts", "level", "logger", "msg", "request_id"}
HEX32 = re.compile(r"^[0-9a-f]{32}$")


@pytest.fixture(autouse=True)
def _clear_overrides():
    yield
    api.app.dependency_overrides.clear()


def _anon():
    from fastapi.testclient import TestClient

    return TestClient(api.app)


def _no_llm():
    api.app.dependency_overrides[api.llm_dep] = lambda: RaisingLLM(AssertionError("LLM must not be called"))


# ----------------------------------------------------------------- S1 auth
PROTECTED = [
    ("post", "/soap", {"json": {"transcript": TRANSCRIPT}}),
    ("post", "/transcribe", {"files": {"file": ("a.wav", b"RIFF", "audio/wav")}}),
    ("post", "/jobs", {"files": {"file": ("a.wav", b"RIFF", "audio/wav")}}),
    ("get", "/jobs/abc", {}),
]


@pytest.mark.parametrize("method,path,kw", PROTECTED)
@pytest.mark.parametrize(
    "headers", [{}, {"X-API-Key": "wrong"}, {"X-API-Key": TEST_API_KEY + "x"}, {"X-API-Key": "ключ".encode()}]
)
def test_protected_endpoints_401_without_valid_key(job_runner, method, path, kw, headers):
    _no_llm()
    r = getattr(_anon(), method)(path, headers=headers, **kw)
    err = _assert_envelope(r, 401, "unauthorized")
    assert err["request_id"] == r.headers["X-Request-ID"]


def test_valid_key_is_accepted():
    api.app.dependency_overrides[api.llm_dep] = lambda: FakeLLM()
    r = make_client().post("/soap", json={"transcript": TRANSCRIPT})
    assert r.status_code == 200, r.text


def test_any_configured_key_is_accepted():
    api.app.dependency_overrides[api.settings_dep] = lambda: make_settings(api_keys={TEST_API_KEY, OTHER_KEY})
    api.app.dependency_overrides[api.llm_dep] = lambda: FakeLLM()
    r = _anon().post("/soap", json={"transcript": TRANSCRIPT}, headers={"X-API-Key": OTHER_KEY})
    assert r.status_code == 200, r.text


@pytest.mark.parametrize("path", ["/health", "/openapi.json", "/docs"])
def test_open_routes_need_no_key(path):
    assert _anon().get(path).status_code == 200


def test_ready_needs_no_key_and_reports_pass_fail_only():
    api.app.dependency_overrides[api.asr_ready_dep] = lambda: {"ok": True, "mode": "warmup"}
    api.app.dependency_overrides[api.llm_ready_dep] = lambda: True
    r = _anon().get("/ready")
    assert r.status_code == 200
    assert r.json() == {"status": "ready", "checks": {"asr_model": {"ok": True}, "llm_endpoint": {"ok": True}}}


def test_no_keys_configured_is_503_not_open():
    api.app.dependency_overrides[api.settings_dep] = lambda: make_settings(api_keys=frozenset())
    _no_llm()
    for headers in ({}, {"X-API-Key": "anything"}):
        _assert_envelope(
            _anon().post("/soap", json={"transcript": TRANSCRIPT}, headers=headers), 503, "auth_not_configured"
        )


def test_auth_disabled_explicitly_allows_anonymous():
    api.app.dependency_overrides[api.settings_dep] = lambda: make_settings(api_keys=frozenset(), auth_disabled=True)
    api.app.dependency_overrides[api.llm_dep] = lambda: FakeLLM()
    assert _anon().post("/soap", json={"transcript": TRANSCRIPT}).status_code == 200


def test_unauthenticated_job_upload_leaves_no_temp_files_and_no_job(job_runner, captured_dirs):
    _use()
    r = _anon().post("/jobs", files={"file": ("a.wav", b"x" * 4096, "audio/wav")})
    _assert_envelope(r, 401, "unauthorized")
    assert captured_dirs == [] and job_runner.store.count_active() == 0


def test_auth_runs_before_other_dependencies():
    def boom():
        raise AssertionError("must not be built for an unauthenticated request")

    api.app.dependency_overrides[api.llm_dep] = boom
    _assert_envelope(_anon().post("/soap", json={"transcript": TRANSCRIPT}), 401, "unauthorized")


# ----------------------------------------------------------------- I2 auth gate (before the body is read)
@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_malformed_json_without_valid_key_is_401_not_422(headers):
    _no_llm()
    r = _anon().post("/soap", content=b"{not json", headers={"Content-Type": "application/json", **headers})
    err = _assert_envelope(r, 401, "unauthorized")
    assert err["request_id"] == r.headers["X-Request-ID"]


def test_auth_gate_no_keys_configured_is_503_before_body():
    api.app.dependency_overrides[api.settings_dep] = lambda: make_settings(api_keys=frozenset())
    r = _anon().post("/soap", content=b"{not json", headers={"Content-Type": "application/json"})
    _assert_envelope(r, 503, "auth_not_configured")


def test_auth_gate_lets_disabled_auth_through():
    api.app.dependency_overrides[api.settings_dep] = lambda: make_settings(api_keys=frozenset(), auth_disabled=True)
    r = _anon().post("/soap", content=b"{not json", headers={"Content-Type": "application/json"})
    _assert_envelope(r, 422, "invalid_request")  # past the gate: the route parsed (and rejected) the body


def _asgi_call(path, headers):
    """Drive the app directly and count receive() calls: proves the gate answers without reading the body."""
    import asyncio

    receives, sent = [], []

    async def receive():
        receives.append(1)
        return {"type": "http.request", "body": b"--b\r\n" + b"x" * 1000, "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [(b"content-type", b"multipart/form-data; boundary=b"), *headers],
        "client": ("127.0.0.1", 1),
        "server": ("testserver", 80),
    }
    asyncio.run(api.app(scope, receive, send))
    return receives, sent


@pytest.mark.parametrize("path", ["/jobs", "/transcribe"])
def test_unauthenticated_upload_is_answered_without_reading_the_body(path):
    receives, sent = _asgi_call(path, [])
    assert receives == []
    assert sent[0]["type"] == "http.response.start" and sent[0]["status"] == 401
    assert json.loads(sent[1]["body"])["error"]["code"] == "unauthorized"


def test_public_paths_skip_the_gate():
    assert (
        frozenset({"/health", "/ready", "/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"})
        == api._AuthGateMiddleware.PUBLIC_PATHS
    )
    assert _anon().get("/redoc").status_code == 200


# ----------------------------------------------------------------- S1 rate limiting
def test_rate_limiter_fixed_window(clock):
    limiter = api.RateLimiter(clock=clock)
    clock.now = 1_800_000_000.0  # a window boundary (divisible by 60)
    assert [limiter.hit("a", 3) for _ in range(3)] == [None, None, None]
    clock.advance(10)
    assert limiter.hit("a", 3) == 50  # seconds until the window resets
    assert limiter.hit("b", 3) is None  # per key
    clock.advance(50)
    assert limiter.hit("a", 3) is None  # new window


def test_rate_limiter_retry_after_is_at_least_one_second(clock):
    limiter = api.RateLimiter(clock=clock)
    clock.now = 1_800_000_059.5
    assert limiter.hit("a", 1) is None
    assert limiter.hit("a", 1) == 1


def test_rate_limiter_is_thread_safe():
    limiter = api.RateLimiter(clock=lambda: 0.0)
    allowed = []

    def worker():
        allowed.append(sum(limiter.hit("k", 500) is None for _ in range(200)))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(allowed) == 500


def test_429_after_limit_then_window_resets(job_runner, clock):
    clock.now = 1_800_000_000.0
    limiter = api.RateLimiter(clock=clock)
    api.app.dependency_overrides[api.rate_limiter_dep] = lambda: limiter
    api.app.dependency_overrides[api.settings_dep] = lambda: make_settings(
        rate_limit_per_minute=2, api_keys={TEST_API_KEY, OTHER_KEY}
    )
    client = make_client()
    assert [client.get("/jobs/x").status_code for _ in range(2)] == [404, 404]
    r = client.get("/jobs/x")
    err = _assert_envelope(r, 429, "rate_limited")
    assert r.headers["Retry-After"] == "60" and err["request_id"] == r.headers["X-Request-ID"]
    assert client.get("/jobs/x", headers={"X-API-Key": OTHER_KEY}).status_code == 404  # other key unaffected
    clock.advance(60)
    assert client.get("/jobs/x").status_code == 404


def test_invalid_keys_do_not_consume_or_create_buckets(clock):
    limiter = api.RateLimiter(clock=clock)
    api.app.dependency_overrides[api.rate_limiter_dep] = lambda: limiter
    api.app.dependency_overrides[api.settings_dep] = lambda: make_settings(rate_limit_per_minute=1)
    for i in range(5):
        _anon().get("/jobs/x", headers={"X-API-Key": f"bad-{i}"})
    assert limiter._windows == {}


# ----------------------------------------------------------------- request-body size guard
@pytest.fixture
def tiny_cap(monkeypatch):
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 100)
    monkeypatch.setattr(api, "MULTIPART_OVERHEAD_BYTES", 0)


def _drive_guard(headers, chunks):
    """Run _BodySizeLimitMiddleware around an app that reads the whole body; count what crosses each side."""
    import asyncio

    upstream_calls, delivered, sent = [], [], []
    pending = list(chunks)

    async def receive():
        upstream_calls.append(1)
        body = pending.pop(0) if pending else b""
        return {"type": "http.request", "body": body, "more_body": bool(pending)}

    async def send(message):
        sent.append(message)

    async def app(scope, rcv, snd):
        while True:
            message = await rcv()
            if message["type"] != "http.request":
                break  # the guard cut the body off: it looks like a client disconnect
            delivered.append(len(message.get("body", b"")))
            if not message.get("more_body"):
                break
        await JSONResponse({"ok": True})(scope, rcv, snd)  # dropped by the guard after a 413

    scope = {"type": "http", "method": "POST", "path": "/transcribe", "headers": headers, "query_string": b""}
    asyncio.run(api._BodySizeLimitMiddleware(app)(scope, receive, send))
    return upstream_calls, delivered, sent


def _status_and_code(sent):
    start = next(m for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return start["status"], json.loads(body)["error"]["code"]


def test_content_length_over_cap_is_413_before_body_is_read(tiny_cap):
    upstream, delivered, sent = _drive_guard([(b"content-length", b"1000")], [b"x" * 1000])
    assert upstream == [] and delivered == []  # nothing read, nothing reached the app
    assert _status_and_code(sent) == (413, "file_too_large")


def test_chunked_body_over_cap_is_413_and_the_app_never_reads_past_the_cap(tiny_cap):
    upstream, delivered, sent = _drive_guard([], [b"x" * 40] * 50)  # 2000 bytes, no Content-Length, cap 100
    assert sum(delivered) <= 100  # the chunk that crosses the cap is never handed to the app
    assert len(upstream) == 3  # 40 + 40 + 40 > 100: reading stops at the first chunk over the cap
    assert _status_and_code(sent) == (413, "file_too_large")
    assert [m["type"] for m in sent].count("http.response.start") == 1  # the app's own response was dropped


def test_oversized_upload_end_to_end_is_413_with_request_id(tiny_cap, captured_dirs):
    r = make_client().post("/transcribe", files={"file": ("a.wav", b"x" * 1000, "audio/wav")})
    err = _assert_envelope(r, 413, "file_too_large")
    assert err["request_id"] == r.headers["X-Request-ID"]
    assert captured_dirs == []


def test_body_under_cap_passes_the_guard(monkeypatch):
    monkeypatch.setattr(api, "MULTIPART_OVERHEAD_BYTES", 0)
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 10_000)
    api.app.dependency_overrides[api.llm_dep] = lambda: FakeLLM()
    assert make_client().post("/soap", json={"transcript": TRANSCRIPT}).status_code == 200


# ----------------------------------------------------------------- S2 request ids
def test_safe_incoming_request_id_is_echoed():
    r = make_client().get("/health", headers={"X-Request-ID": "abc.DEF_1-2"})
    assert r.headers["X-Request-ID"] == "abc.DEF_1-2"


@pytest.mark.parametrize("incoming", [None, "has space", "x" * 65, "<script>", ""])
def test_unsafe_or_missing_request_id_is_replaced(incoming):
    headers = {} if incoming is None else {"X-Request-ID": incoming}
    r = make_client().get("/nope", headers=headers)
    assert HEX32.match(r.headers["X-Request-ID"])
    assert r.json()["error"]["request_id"] == r.headers["X-Request-ID"]


def test_500_envelope_carries_the_request_id(json_logs):
    def boom():
        raise RuntimeError(SECRET)

    api.app.dependency_overrides[api.llm_dep] = boom
    r = make_client().post("/soap", json={"transcript": TRANSCRIPT})
    err = _assert_envelope(r, 500, "internal_error")
    assert err["request_id"] == r.headers["X-Request-ID"]
    lines = json_logs()
    unhandled = [ln for ln in lines if ln["logger"] == "medscribe.api"]
    assert unhandled and unhandled[0]["error_type"] == "RuntimeError"
    access = [ln for ln in lines if ln["logger"] == "medscribe.access"]
    assert len(access) == 1 and access[0]["status_code"] == 500
    assert all(ln["request_id"] == err["request_id"] for ln in lines)
    assert SECRET not in json.dumps(lines)


# ----------------------------------------------------------------- S2 JSON logs + stage latency
@pytest.fixture
def json_logs():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("medscribe")
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    yield lambda: [json.loads(line) for line in stream.getvalue().splitlines()]
    logger.removeHandler(handler)
    logger.setLevel(level)


def _by_stage(lines):
    return {ln["stage"]: ln for ln in lines if "stage" in ln}


def test_soap_request_log_line_snapshot(json_logs):
    api.app.dependency_overrides[api.llm_dep] = lambda: FakeLLM()
    r = make_client().post("/soap", json={"transcript": TRANSCRIPT})
    assert r.status_code == 200, r.text
    lines = json_logs()
    rid = r.headers["X-Request-ID"]
    assert lines and all(ln["request_id"] == rid for ln in lines)
    stages = _by_stage(lines)
    assert set(stages) == {"llm_generate", "validate", "total"}
    assert set(stages["total"]) == BASE_KEYS | {"stage", "duration_ms", "method", "path", "status_code"}
    assert (
        stages["total"]["logger"],
        stages["total"]["method"],
        stages["total"]["path"],
        stages["total"]["status_code"],
    ) == ("medscribe.access", "POST", "/soap", 200)
    assert set(stages["llm_generate"]) == BASE_KEYS | {
        "stage",
        "duration_ms",
        "model",
        "prompt_tokens",
        "completion_tokens",
    }
    assert stages["llm_generate"]["model"] == "fake"
    assert set(stages["validate"]) == BASE_KEYS | {"stage", "duration_ms"}
    for ln in stages.values():
        assert isinstance(ln["duration_ms"], (int, float)) and ln["duration_ms"] >= 0
        assert ln["level"] == "INFO"
    raw = json.dumps(lines)
    assert TRANSCRIPT not in raw
    for fragment in ("right knee", "meniscus", "7 out of 10", "Physical therapy"):
        assert fragment not in raw


@needs_ffmpeg
def test_job_stage_lines_carry_the_submitting_request_id(job_runner, json_logs):
    _use()
    client = make_client()
    r = _submit(client)
    assert r.status_code == 202, r.text
    assert _poll(client, r.json()["job_id"])["status"] == "succeeded"
    stage_lines = [ln for ln in json_logs() if ln.get("stage") in ("asr", "llm_generate", "validate")]
    assert {ln["stage"] for ln in stage_lines} == {"asr", "llm_generate", "validate"}
    assert all(ln["request_id"] == r.headers["X-Request-ID"] for ln in stage_lines)
    assert set(_by_stage(stage_lines)["asr"]) == BASE_KEYS | {"stage", "duration_ms", "model"}
    assert TRANSCRIPT not in json.dumps(json_logs())


@needs_ffmpeg
def test_transcribe_logs_asr_stage(asr_slots, json_logs):
    api.app.dependency_overrides[api.transcriber_dep] = lambda: StubTranscriber()
    r = make_client().post("/transcribe", files={"file": ("a.wav", _tone(1), "audio/wav")})
    assert r.status_code == 200, r.text
    assert _by_stage(json_logs())["asr"]["request_id"] == r.headers["X-Request-ID"]


def _record(**extra):
    rec = logging.LogRecord("medscribe.x", logging.WARNING, __file__, 1, "hello %s", ("world",), None)
    rec.__dict__.update(extra)
    return rec


def test_formatter_emits_only_whitelisted_extras():
    line = json.loads(JsonFormatter().format(_record(transcript=SECRET, stage="asr", duration_ms=1.5, foo="bar")))
    assert set(line) == BASE_KEYS | {"stage", "duration_ms"}
    assert line["msg"] == "hello world" and line["level"] == "WARNING" and line["logger"] == "medscribe.x"
    assert line["request_id"] is None
    assert re.match(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$", line["ts"])


def test_formatter_never_renders_exception_text():
    try:
        raise ValueError(SECRET)
    except ValueError:
        import sys

        rec = _record(exc_info=sys.exc_info())
    out = JsonFormatter().format(rec)
    assert SECRET not in out and "Traceback" not in out
    assert json.loads(out)["error_type"] == "ValueError"


def test_formatter_reads_request_id_from_contextvar():
    token = request_id_var.set("rid-1")
    try:
        assert json.loads(JsonFormatter().format(_record()))["request_id"] == "rid-1"
    finally:
        request_id_var.reset(token)


def test_llm_logs_use_contextvar_request_id(json_logs):
    from tests.test_llm import SCHEMA, _resp
    from tests.test_llm import make_client as make_llm

    llm, _ = make_llm(_resp(f"not json {SECRET}"), _resp(f"not json {SECRET}"))
    token = request_id_var.set("rid-llm")
    try:
        with pytest.raises(MedScribeError):
            llm.chat_json([{"role": "user", "content": SECRET}], json_schema=SCHEMA)
    finally:
        request_id_var.reset(token)
    lines = [ln for ln in json_logs() if ln["logger"] == "medscribe.llm"]
    assert lines and all(ln["request_id"] == "rid-llm" for ln in lines)
    assert all("rid-llm" in ln["msg"] for ln in lines)
    assert {"model", "attempt", "error_type"} <= set(lines[0])
    assert SECRET not in json.dumps(json_logs())


def test_configure_logging_is_idempotent():
    configure_logging()
    configure_logging()
    root = logging.getLogger()
    json_handlers = [h for h in root.handlers if isinstance(h.formatter, JsonFormatter)]
    assert len(json_handlers) == 1 and root.level == logging.INFO


def test_lifespan_configures_logging(monkeypatch):
    calls = []
    settings = make_settings()
    monkeypatch.setattr(api, "settings_dep", lambda: settings)
    monkeypatch.setattr(api, "configure_logging", lambda: calls.append(1))
    with _anon():
        pass
    assert calls == [1]


QUIET_LOGGERS = [
    "httpx",
    "httpcore",
    "openai",
    "faster_whisper",
    "huggingface_hub",
    "urllib3",
    "multipart",
    "python_multipart",
]


def test_configure_logging_quiets_chatty_libraries():
    """M1: these libraries can log request/response bodies or file names at INFO/DEBUG."""
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.NOTSET)
    configure_logging()
    for name in QUIET_LOGGERS:
        assert logging.getLogger(name).level == logging.WARNING, name
