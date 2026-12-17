"""Structured JSON logs (one object per line) and the per-request id they carry.

PHI guard: a line holds only the fixed keys plus extras named in `EXTRA_FIELDS`, which carry ids, timings, counts,
model names and error *types*; any other `extra=` attribute is dropped and exception text/tracebacks are never
rendered. `msg` is the logger's own format string filled in by our code, which never interpolates transcript or
completion text (see D1).
"""

from __future__ import annotations

import json
import logging
import time
from contextvars import ContextVar

# Set by the API's request-id middleware; copied into job threads, so library code can log it without a parameter.
request_id_var: ContextVar[str | None] = ContextVar("medscribe_request_id", default=None)

EXTRA_FIELDS = (
    "stage",
    "duration_ms",
    "status_code",
    "method",
    "path",
    "model",
    "attempt",
    "prompt_tokens",
    "completion_tokens",
    "error_type",
    "job_id",
)


def current_request_id() -> str | None:
    return request_id_var.get()


def elapsed_ms(started: float) -> float:
    """Milliseconds since `started` (a time.perf_counter() value), rounded to 0.1 ms."""
    return round((time.perf_counter() - started) * 1000, 1)


class JsonFormatter(logging.Formatter):
    """Keys: ts, level, logger, msg, request_id, then any whitelisted extras present on the record."""

    def format(self, record: logging.LogRecord) -> str:
        line = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": getattr(record, "request_id", None) or request_id_var.get(),
        }
        for key in EXTRA_FIELDS:
            if key in record.__dict__:
                line[key] = record.__dict__[key]
        if record.exc_info and record.exc_info[0] is not None and "error_type" not in line:
            line["error_type"] = record.exc_info[0].__name__  # the type only: exception text can hold PHI
        return json.dumps(line, default=str)


# Third-party loggers that can emit request/response bodies, headers or file names below WARNING.
QUIET_LOGGERS = (
    "httpx",
    "httpcore",
    "openai",
    "faster_whisper",
    "huggingface_hub",
    "urllib3",
    "multipart",
    "python_multipart",
)


def configure_logging(level: int = logging.INFO) -> None:
    """Send all logs to stderr as JSON lines. Idempotent; leaves other handlers alone.

    Keep the level at INFO or above: some libraries (e.g. the OpenAI client) log request bodies at DEBUG.
    """
    root = logging.getLogger()
    if not any(isinstance(h.formatter, JsonFormatter) for h in root.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        root.addHandler(handler)
    root.setLevel(level)
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
