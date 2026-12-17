"""FastAPI service exposing the pipeline over HTTP.

Run:  uvicorn medscribe.api:app --reload     (docs at http://127.0.0.1:8000/docs)

Endpoints
  GET  /health        liveness + configured models (no external calls)
  GET  /ready         readiness: ASR model loaded and LLM endpoint reachable (503 otherwise)
  POST /jobs          multipart audio file -> 202 {job_id, status, status_url}; ASR then SOAP run in the background
  GET  /jobs/{id}     job status, then {"transcript", "soap"} or a safe {"code", "message"} error
  POST /transcribe    multipart audio file -> verbatim transcript (+ segments), synchronous
  POST /soap          {"transcript": "..."} -> validated SOAP note (+ markdown, validation report)

Every error response uses one envelope: {"error": {"code", "message", "request_id"}}.

Security and observability
  * Every endpoint except /health, /ready and the OpenAPI docs needs an `X-API-Key` header holding one of the
    keys in MEDSCRIBE_API_KEYS (401 "unauthorized" otherwise). With no keys configured those endpoints answer
    503 "auth_not_configured"; MEDSCRIBE_AUTH_DISABLED=true turns auth off explicitly (local development only).
  * Each key gets RATE_LIMIT_PER_MINUTE requests per fixed one-minute window (429 "rate_limited" + Retry-After).
    The counter lives in process memory: each worker process counts on its own.
  * Every response carries `X-Request-ID` (the caller's, if it is 1-64 chars of [A-Za-z0-9._-], else a new one);
    logs are JSON lines carrying it, with one access line per request and one line per pipeline stage.
  * Request bodies over the upload cap are refused with 413 before they are read or spooled to disk.
  * Unauthenticated requests are refused (401/503) from the headers alone, before the body is read or spooled.

Endpoints are plain `def` (not `async def`) on purpose: transcription and LLM calls are blocking,
so FastAPI runs them in its worker thread pool instead of blocking the event loop.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import math
import re
import shutil
import tempfile
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, File, Form, HTTPException, Request, Security, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import __version__
from .audio import probe
from .config import Settings, get_settings
from .errors import (
    ASRError,
    AuthError,
    AuthNotConfiguredError,
    InputError,
    LLMError,
    MedScribeError,
    QueueFullError,
    RateLimitedError,
    SchemaError,
    TruncatedOutputError,
)
from .jobs import InMemoryJobStore, Job, JobRunner
from .llm import LLMClient
from .logging_setup import configure_logging, elapsed_ms, request_id_var
from .provenance import Provenance
from .schema import SOAPDocument
from .soap import SOAPResult, transcript_to_soap
from .transcribe import Transcriber, Transcript

log = logging.getLogger("medscribe.api")
access_log = logging.getLogger("medscribe.access")

ALLOWED_SUFFIXES = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".webm", ".mp4"}
MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MB
MULTIPART_OVERHEAD_BYTES = 64 * 1024  # request body allowance on top of the file (multipart boundaries and headers)
REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9._-]{1,64}")  # an incoming X-Request-ID is kept only if it matches
READY_TIMEOUT_S = 3.0  # LLM reachability check in /ready
QUEUE_FULL_RETRY_AFTER_S = 30  # Retry-After on 503 queue_full

# Set once the ASR weights are in memory (startup warm-up or the first successful transcription).
_asr_loaded = threading.Event()


def make_job_runner(settings: Settings, clock: Callable[[], float] = time.time) -> JobRunner:
    """`job_workers` threads run jobs (ASR then SOAP); ASR inside them is bounded by the ASR slots."""
    return JobRunner(
        InMemoryJobStore(settings.job_ttl_seconds, clock=clock),
        max_workers=settings.job_workers,
        describe_error=lambda exc: _error_info(exc)[1:],
    )


def make_asr_slots(settings: Settings) -> threading.BoundedSemaphore:
    """Bounds concurrent use of the shared Whisper model by jobs, /transcribe and the warm-up (`asr_workers`)."""
    return threading.BoundedSemaphore(settings.asr_workers)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    settings = settings_dep()  # fail at boot (ConfigError) on invalid environment, instead of on the first request
    app.state.asr_slots = slots = make_asr_slots(settings)
    app.state.job_runner = runner = make_job_runner(settings)
    if settings.warmup_asr:  # in the background: the app is live at once and becomes ready when loaded
        runner.run(lambda: _warm_up(settings, slots))
    try:
        yield
    finally:
        runner.shutdown()


def _warm_up(settings: Settings, slots: threading.BoundedSemaphore) -> None:
    try:
        with slots:
            _transcriber(settings.whisper_model, settings.asr_backend, settings.asr_allow_fallback).warm_up()
    except Exception as exc:
        log.error("ASR warm-up failed: %s", type(exc).__name__)
        return
    _asr_loaded.set()


app = FastAPI(
    title="MedScribe: Dictation to SOAP",
    version=__version__,
    lifespan=lifespan,
    description="Local Whisper transcription + LLM SOAP structuring with S/O validation.",
)


# ----------------------------------------------------------------- dependencies
@lru_cache
def settings_dep() -> Settings:
    return get_settings()


@lru_cache
def _transcriber(model: str, backend: str, allow_fallback: bool = True) -> Transcriber:
    return Transcriber(model=model, backend=backend, allow_fallback=allow_fallback)


def transcriber_dep(settings: Settings = Depends(settings_dep)) -> Transcriber:
    return _transcriber(settings.whisper_model, settings.asr_backend, settings.asr_allow_fallback)


def llm_dep(settings: Settings = Depends(settings_dep)) -> LLMClient:
    try:
        return LLMClient(settings)
    except LLMError:
        raise HTTPException(
            status_code=503, detail="LLM client is not available (check server configuration)."
        ) from None


def job_runner_dep(request: Request) -> JobRunner:
    runner: JobRunner = request.app.state.job_runner  # created in `lifespan`
    return runner


def asr_slots_dep(request: Request) -> threading.BoundedSemaphore:
    slots: threading.BoundedSemaphore = request.app.state.asr_slots  # created in `lifespan`
    return slots


def asr_ready_dep(settings: Settings = Depends(settings_dep)) -> dict[str, Any]:
    """With warm-up, readiness waits for the weights; without, the model loads on first use and does not gate."""
    if not settings.warmup_asr:
        return {"ok": True, "mode": "lazy"}
    return {"ok": _asr_loaded.is_set(), "mode": "warmup"}


def llm_ready_dep(settings: Settings = Depends(settings_dep)) -> bool:
    """Cheap reachability check: list models once, short timeout, no retries."""
    try:
        LLMClient(settings).client.with_options(timeout=READY_TIMEOUT_S, max_retries=0).models.list()
    except Exception as exc:
        log.warning("Readiness: LLM endpoint check failed: %s", type(exc).__name__)
        return False
    return True


# ----------------------------------------------------------------- auth + rate limiting
class RateLimiter:
    """Fixed-window request counter per API key (thread-safe).

    Per process: with N worker processes a key gets up to N x the limit (a shared store such as Redis is needed
    for a global limit). Only keys that passed auth are counted, so the table is bounded by the configured keys.
    """

    WINDOW_S = 60

    def __init__(self, clock: Callable[[], float] = time.time):
        self._clock = clock
        self._lock = threading.Lock()
        self._windows: dict[str, tuple[int, int]] = {}  # key -> (window number, requests in it)

    def hit(self, key: str, limit: int) -> int | None:
        """Count one request; None if allowed, else the whole seconds until the window resets (>= 1)."""
        now = self._clock()
        window = int(now // self.WINDOW_S)
        with self._lock:
            start, count = self._windows.get(key, (window, 0))
            if start != window:
                count = 0
            if count >= limit:
                return max(1, math.ceil((window + 1) * self.WINDOW_S - now))
            self._windows[key] = (window, count + 1)
        return None


_rate_limiter = RateLimiter()


def rate_limiter_dep() -> RateLimiter:
    return _rate_limiter


_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False, description="One of MEDSCRIBE_API_KEYS.")


def _matching_key(supplied: str | None, keys: frozenset[str]) -> str | None:
    supplied_bytes = (supplied or "").encode()
    match = None
    for key in keys:  # constant-time compare, and no early exit: timing does not reveal which key matched
        if hmac.compare_digest(supplied_bytes, key.encode()):
            match = key
    return match


def require_api_key(
    api_key: str | None = Security(_api_key_header),
    settings: Settings = Depends(settings_dep),
    limiter: RateLimiter = Depends(rate_limiter_dep),
) -> str:
    """Router-level dependency for every protected route: authenticate, then count against the key's limit.

    Returns the principal: the matched key, or "anonymous" when auth is disabled. FastAPI caches it per request, so
    a route that also asks for it (to scope jobs to their owner) does not authenticate or count twice.
    """
    if settings.auth_disabled:
        principal = "anonymous"  # one shared bucket
    elif not settings.api_keys:
        raise AuthNotConfiguredError("No API keys configured.")
    else:
        matched = _matching_key(api_key, settings.api_keys)
        if matched is None:
            raise AuthError("Missing or invalid API key.")
        principal = matched
    retry_after = limiter.hit(principal, settings.rate_limit_per_minute)
    if retry_after is not None:
        raise RateLimitedError("Rate limit exceeded.", retry_after=retry_after)
    return principal


def _owner(principal: str) -> str:
    """What a job stores about its submitter: a hash, so the job store never holds an API key."""
    return hashlib.sha256(principal.encode()).hexdigest()


protected = APIRouter(dependencies=[Depends(require_api_key)])


# ----------------------------------------------------------------- error envelope
def _error(
    request: Request, status: int, code: str, message: str, headers: dict[str, str] | None = None, **extra: Any
) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None)  # set by _RequestContextMiddleware
    return JSONResponse(
        {"error": {"code": code, "message": message, "request_id": request_id}, **extra},
        status_code=status,
        headers=headers,
    )


# (status, code, message) per domain error; checked in order, so subclasses come first. Messages are fixed
# strings: exception text is never returned for anything but our own InputError messages.
_DOMAIN_ERRORS: list[tuple[type[MedScribeError], int, str, str]] = [
    (TruncatedOutputError, 502, "llm_output_truncated", "The language model's output was cut off."),
    (LLMError, 502, "llm_error", "The language model request failed."),
    (SchemaError, 502, "llm_schema_mismatch", "The language model output did not match the SOAP schema."),
    (ASRError, 500, "asr_error", "Speech transcription failed."),
    (QueueFullError, 503, "queue_full", "Too many pending jobs; retry later."),
    (AuthError, 401, "unauthorized", "Missing or invalid API key."),
    (AuthNotConfiguredError, 503, "auth_not_configured", "API authentication is not configured on the server."),
    (RateLimitedError, 429, "rate_limited", "Rate limit exceeded; retry later."),
]
_HTTP_CODES = {404: "not_found", 405: "method_not_allowed", 503: "service_unavailable"}


def _error_info(exc: MedScribeError) -> tuple[int, str, str]:
    """(status, code, safe message) for a domain error; shared by the HTTP handler and failed jobs."""
    if isinstance(exc, InputError):
        return exc.status_code, exc.code, str(exc)
    for cls, status, code, message in _DOMAIN_ERRORS:
        if isinstance(exc, cls):
            return status, code, message
    return 500, "internal_error", "Internal server error."


@app.exception_handler(MedScribeError)
def _domain_error(request: Request, exc: MedScribeError) -> JSONResponse:
    return _error(request, *_error_info(exc))


@app.exception_handler(QueueFullError)
def _queue_full(request: Request, exc: QueueFullError) -> JSONResponse:
    return _error(request, *_error_info(exc), headers={"Retry-After": str(QUEUE_FULL_RETRY_AFTER_S)})


@app.exception_handler(RateLimitedError)
def _rate_limited(request: Request, exc: RateLimitedError) -> JSONResponse:
    return _error(request, *_error_info(exc), headers={"Retry-After": str(exc.retry_after)})


@app.exception_handler(StarletteHTTPException)
def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    message = exc.detail if isinstance(exc.detail, str) else "HTTP error."
    return _error(request, exc.status_code, _HTTP_CODES.get(exc.status_code, "http_error"), message)


@app.exception_handler(RequestValidationError)
def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    # Locations only: pydantic's `input`/`msg` can echo request content (PHI).
    locs = sorted({".".join(str(p) for p in err["loc"]) for err in exc.errors()})
    return _error(request, 422, "invalid_request", f"Invalid request at: {', '.join(locs)}")


class _CatchAllMiddleware:
    """Innermost-of-ServerErrorMiddleware catch-all for unexpected exceptions.

    Starlette's own `Exception` handler runs in ServerErrorMiddleware, which re-raises after responding, so the
    server would log the traceback (exception text can hold patient data). Catching here means nothing
    propagates; we log the exception type only (no exc_info) and return the standard 500 envelope.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        started = False

        async def tracking_send(message: Message) -> None:
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self.app(scope, receive, tracking_send)
        except Exception as exc:
            log.error("Unhandled %s", type(exc).__name__, extra={"error_type": type(exc).__name__})
            if not started:
                response = _error(Request(scope), 500, "internal_error", "Internal server error.")
                await response(scope, receive, send)


class _BodySizeLimitMiddleware:
    """Refuses request bodies over the upload cap (413 file_too_large) before the app reads them.

    Starlette spools multipart uploads to the system temp dir before the handler runs, so the handler's own size
    check comes too late. A declared Content-Length over the cap is refused without reading; a body without one
    (chunked) is counted as it streams and cut off once over the cap: the 413 is sent and the app then sees a
    client disconnect, whose own response is dropped.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        limit = MAX_UPLOAD_BYTES + MULTIPART_OVERHEAD_BYTES  # read per request (tests patch the cap)
        length = Headers(scope=scope).get("content-length", "")
        if length.isdigit() and int(length) > limit:
            return await _too_large(scope, receive, send)
        received, rejected, started = 0, False, False

        async def limited_receive() -> Message:
            nonlocal received, rejected
            if rejected:
                return {"type": "http.disconnect"}
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    rejected = True
                    if not started:
                        await _too_large(scope, receive, send)
                    return {"type": "http.disconnect"}
            return message

        async def guarded_send(message: Message) -> None:
            nonlocal started
            if not rejected:
                started = started or message["type"] == "http.response.start"
                await send(message)

        await self.app(scope, limited_receive, guarded_send)


async def _too_large(scope: Scope, receive: Receive, send: Send) -> None:
    await _error(Request(scope), 413, "file_too_large", "File too large.")(scope, receive, send)


class _AuthGateMiddleware:
    """Rejects unauthenticated requests from the headers alone, before any body is read, parsed or spooled.

    Without it FastAPI parses a JSON body (answering 422 to a caller with no key) and Starlette spools a multipart
    upload to disk before `require_api_key` runs. The gate mirrors its checks (auth disabled -> pass; no keys -> 503
    auth_not_configured; missing or wrong key -> 401 unauthorized, constant-time compare) but does not count against
    the rate limit: `require_api_key` stays the authority and does that once the request reaches a route.
    """

    PUBLIC_PATHS = frozenset({"/health", "/ready", "/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"})

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] in self.PUBLIC_PATHS:
            return await self.app(scope, receive, send)
        overrides = getattr(scope.get("app"), "dependency_overrides", {})  # tests override settings_dep
        settings: Settings = overrides.get(settings_dep, settings_dep)()
        if not settings.auth_disabled:
            error: MedScribeError
            if not settings.api_keys:
                error = AuthNotConfiguredError("No API keys configured.")
            elif _matching_key(Headers(scope=scope).get("x-api-key"), settings.api_keys) is None:
                error = AuthError("Missing or invalid API key.")
            else:
                return await self.app(scope, receive, send)
            return await _error(Request(scope), *_error_info(error))(scope, receive, send)
        await self.app(scope, receive, send)


class _RequestContextMiddleware:
    """Outermost: assigns the request id (request.state, contextvar, X-Request-ID response header) and writes one
    access log line per request (stage "total"), including 500s produced by `_CatchAllMiddleware` inside it."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        incoming = Headers(scope=scope).get("x-request-id", "")
        request_id = incoming if REQUEST_ID_PATTERN.fullmatch(incoming) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        token = request_id_var.set(request_id)
        started, status = time.perf_counter(), 500

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)["X-Request-ID"] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            access_log.info(
                "%s %s %d",
                scope["method"],
                scope["path"],
                status,
                extra={
                    "stage": "total",
                    "method": scope["method"],
                    "path": scope["path"],
                    "status_code": status,
                    "duration_ms": elapsed_ms(started),
                },
            )
            request_id_var.reset(token)


# Added inside-out: request context wraps the catch-all, which wraps the auth gate, which wraps the body-size guard.
app.add_middleware(_BodySizeLimitMiddleware)
app.add_middleware(_AuthGateMiddleware)
app.add_middleware(_CatchAllMiddleware)
app.add_middleware(_RequestContextMiddleware)


# ----------------------------------------------------------------- schemas
class SegmentOut(BaseModel):
    start: float
    end: float
    text: str


class TranscriptOut(BaseModel):
    text: str
    segments: list[SegmentOut]
    backend: str
    model: str
    audio_duration_s: float
    elapsed_s: float
    real_time_factor: float


class SOAPRequest(BaseModel):
    transcript: str = Field(min_length=1)  # upper bound: settings.max_transcript_chars, checked in the endpoint
    use_judge: bool | None = None  # None -> settings.use_judge


class SOAPOut(BaseModel):
    note: SOAPDocument
    markdown: str
    validation: dict[str, Any]
    llm_usage: dict[str, Any]
    provenance: Provenance


class JobAccepted(BaseModel):
    job_id: str
    status: str
    status_url: str


# ----------------------------------------------------------------- helpers
def _save_upload(file: UploadFile, settings: Settings) -> tuple[Path, Path]:
    """Validate an upload into a new private temp dir; return (dir, audio path). The caller owns the dir.

    On any validation failure the dir is removed here and the InputError propagates.
    """
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise InputError(
            f"Unsupported file type. Allowed: {sorted(ALLOWED_SUFFIXES)}", code="unsupported_media", status_code=415
        )
    tmp_dir = Path(tempfile.mkdtemp())  # mode 0700: only this process can read the upload
    try:
        path = tmp_dir / f"upload{suffix}"
        size = 0
        with path.open("wb") as out:
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise InputError("File too large.", code="file_too_large", status_code=413)
                out.write(chunk)
        meta = probe(path)  # InputError 415 unless it is decodable audio
        if meta["duration_s"] > settings.max_audio_seconds:
            raise InputError(
                f"Audio longer than the {settings.max_audio_seconds:g} s limit.", code="audio_too_long", status_code=413
            )
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return tmp_dir, path


def _transcribe(
    transcriber: Transcriber, path: Path, slots: threading.BoundedSemaphore, max_seconds: float
) -> Transcript:
    with slots:  # ASR only: the SOAP/LLM step of a job runs outside the slot
        started = time.perf_counter()
        t = transcriber.transcribe(path, max_seconds=max_seconds)  # decoded-length cap: headers can lie
        log.info("stage asr done", extra={"stage": "asr", "duration_ms": elapsed_ms(started), "model": t.model})
    _asr_loaded.set()
    return t


def _transcript_out(t: Transcript) -> TranscriptOut:
    return TranscriptOut(
        text=t.text,
        segments=[SegmentOut(start=s.start, end=s.end, text=s.text) for s in t.segments],
        backend=t.backend,
        model=t.model,
        audio_duration_s=t.audio_duration_s,
        elapsed_s=t.elapsed_s,
        real_time_factor=t.real_time_factor,
    )


def _soap_out(r: SOAPResult) -> SOAPOut:
    return SOAPOut(
        note=r.note, markdown=r.markdown, validation=r.report.to_dict(), llm_usage=r.llm_usage, provenance=r.provenance
    )


def _job_view(job: Job) -> dict[str, Any]:
    view: dict[str, Any] = {
        "job_id": job.id,
        "status": job.status,
        "created_at": _iso(job.created_at),
        "updated_at": _iso(job.updated_at),
    }
    if job.result is not None:
        view["result"] = job.result
    if job.error is not None:
        view["error"] = job.error
    return view


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat()


# ----------------------------------------------------------------- routes
@app.get("/health")
def health(settings: Settings = Depends(settings_dep)) -> dict[str, Any]:
    return {
        "status": "ok",
        "version": __version__,
        "asr_backend_configured": settings.asr_backend,
        "whisper_model": settings.whisper_model,
        "llm_model": settings.llm_model,
        "llm_configured": bool(settings.openrouter_api_key),
    }


@app.get("/ready", response_model=None)  # returns a plain dict or the 503 envelope
def ready(
    request: Request, asr: dict[str, Any] = Depends(asr_ready_dep), llm_reachable: bool = Depends(llm_ready_dep)
) -> dict[str, Any] | JSONResponse:
    checks = {"asr_model": {"ok": asr["ok"]}, "llm_endpoint": {"ok": llm_reachable}}  # pass/fail only: no config
    if all(check["ok"] for check in checks.values()):
        return {"status": "ready", "checks": checks}
    return _error(request, 503, "not_ready", "Service is not ready.", checks=checks)


@protected.post("/transcribe", response_model=TranscriptOut)
def transcribe(
    file: UploadFile = File(...),
    settings: Settings = Depends(settings_dep),
    transcriber: Transcriber = Depends(transcriber_dep),
    slots: threading.BoundedSemaphore = Depends(asr_slots_dep),
) -> TranscriptOut:
    # Runs in FastAPI's thread pool; the ASR slots (shared with jobs) bound concurrent use of the model.
    tmp_dir, path = _save_upload(file, settings)
    try:
        t = _transcribe(transcriber, path, slots, settings.max_audio_seconds)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return _transcript_out(t)


@protected.post("/jobs", status_code=202, response_model=JobAccepted)
def create_job(
    file: UploadFile = File(...),
    use_judge: bool | None = Form(None),
    settings: Settings = Depends(settings_dep),
    transcriber: Transcriber = Depends(transcriber_dep),
    llm: LLMClient = Depends(llm_dep),
    runner: JobRunner = Depends(job_runner_dep),
    slots: threading.BoundedSemaphore = Depends(asr_slots_dep),
    principal: str = Depends(require_api_key),
) -> JobAccepted:
    if runner.store.count_active() >= settings.max_pending_jobs:
        raise QueueFullError("Too many pending jobs.")  # backpressure before the upload touches our disk
    tmp_dir, path = _save_upload(file, settings)  # fast and synchronous: bad input fails here, not in the job

    def work() -> dict[str, Any]:
        t = _transcribe(transcriber, path, slots, settings.max_audio_seconds)
        r = transcript_to_soap(
            t.text, settings=settings, llm=llm, use_judge=use_judge, transcript_meta=t.asr_provenance()
        )
        return {"transcript": _transcript_out(t).model_dump(mode="json"), "soap": _soap_out(r).model_dump(mode="json")}

    # The worker removes tmp_dir when the job ends; submit() removes it if the job is refused or queueing fails.
    # The cap is checked again atomically in submit(): the pre-check above can race with other uploads.
    job = runner.submit(
        work,
        cleanup=lambda: shutil.rmtree(tmp_dir, ignore_errors=True),
        max_active=settings.max_pending_jobs,
        owner=_owner(principal),
    )
    return JobAccepted(job_id=job.id, status=job.status, status_url=f"/jobs/{job.id}")


@protected.get("/jobs/{job_id}")
def get_job(
    job_id: str, runner: JobRunner = Depends(job_runner_dep), principal: str = Depends(require_api_key)
) -> dict[str, Any]:
    job = runner.store.get(job_id)
    # Another caller's job answers exactly like an unknown one, so job ids cannot be probed across keys.
    if job is None or not hmac.compare_digest(job.owner or "", _owner(principal)):
        raise InputError("Job not found (unknown or expired).", code="job_not_found", status_code=404)
    return _job_view(job)


@protected.post("/soap", response_model=SOAPOut)
def soap(req: SOAPRequest, settings: Settings = Depends(settings_dep), llm: LLMClient = Depends(llm_dep)) -> SOAPOut:
    if len(req.transcript) > settings.max_transcript_chars:
        raise InputError(
            f"Transcript longer than the {settings.max_transcript_chars} character limit.", code="transcript_too_long"
        )
    return _soap_out(transcript_to_soap(req.transcript, settings=settings, llm=llm, use_judge=req.use_judge))


app.include_router(protected)
