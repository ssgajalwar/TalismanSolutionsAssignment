"""Background jobs for long-running work (ASR then SOAP), so an upload request returns at once.

Jobs live in memory behind the small `JobStore` interface (a Redis store can replace it later).
Finished jobs expire `ttl_seconds` after they finish; expired jobs are purged lazily on access and creation.
Job errors hold only safe codes and fixed messages, never exception text (it can contain patient data).
"""

from __future__ import annotations

import contextvars
import logging
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any, Literal

from .errors import MedScribeError, QueueFullError

log = logging.getLogger("medscribe.jobs")

JobStatus = Literal["queued", "running", "succeeded", "failed"]
FINISHED: frozenset[str] = frozenset({"succeeded", "failed"})
INTERNAL_ERROR = {"code": "internal_error", "message": "Internal server error."}


@dataclass(frozen=True)
class Job:
    id: str
    status: JobStatus
    created_at: float  # epoch seconds
    updated_at: float
    result: dict[str, Any] | None = None
    error: dict[str, str] | None = None  # {"code", "message"}: safe text only
    expires_at: float | None = None  # set when the job finishes
    owner: str | None = None  # sha256 hex of the submitting principal (API key or "anonymous"); never the key itself


class JobStore(ABC):
    @abstractmethod
    def create(self, max_active: int | None = None, owner: str | None = None) -> Job | None:
        """Create a queued job owned by `owner`; None (nothing created) if `max_active` unfinished jobs exist."""

    @abstractmethod
    def count_active(self) -> int:
        """Number of unfinished (queued or running) jobs."""

    @abstractmethod
    def get(self, job_id: str) -> Job | None:
        """The job, or None if unknown or expired."""

    @abstractmethod
    def update(self, job_id: str, **changes: Any) -> Job | None:
        """Apply `changes`, stamp `updated_at` (and `expires_at` on finishing); None if the job is gone."""

    @abstractmethod
    def purge_expired(self) -> int:
        """Delete expired jobs; return how many were deleted."""


class InMemoryJobStore(JobStore):
    """Thread-safe dict of immutable `Job` records. Unfinished jobs never expire."""

    def __init__(self, ttl_seconds: float, clock: Callable[[], float] = time.time):
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def create(self, max_active: int | None = None, owner: str | None = None) -> Job | None:
        with self._lock:  # check and insert under one lock: concurrent submits cannot overshoot the cap
            now = self._purge_locked()
            if max_active is not None and self._count_active_locked() >= max_active:
                return None
            job = Job(id=uuid.uuid4().hex, status="queued", created_at=now, updated_at=now, owner=owner)
            self._jobs[job.id] = job
            return job

    def count_active(self) -> int:
        with self._lock:
            return self._count_active_locked()

    def _count_active_locked(self) -> int:
        return sum(1 for j in self._jobs.values() if j.status not in FINISHED)

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            self._purge_locked()
            return self._jobs.get(job_id)

    def update(self, job_id: str, **changes: Any) -> Job | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            now = self._clock()
            if changes.get("status") in FINISHED:
                changes["expires_at"] = now + self.ttl_seconds
            job = self._jobs[job_id] = replace(job, updated_at=now, **changes)
            return job

    def purge_expired(self) -> int:
        with self._lock:
            before = len(self._jobs)
            self._purge_locked()
            return before - len(self._jobs)

    def _purge_locked(self) -> float:
        now = self._clock()
        for job_id in [j.id for j in self._jobs.values() if j.expires_at is not None and j.expires_at <= now]:
            del self._jobs[job_id]
        return now


class JobRunner:
    """Runs jobs on a bounded thread pool. (ASR concurrency inside jobs is bounded separately by the caller.)

    `describe_error(exc) -> (code, message)` turns a MedScribeError into safe text for the job record.
    """

    def __init__(
        self,
        store: JobStore,
        max_workers: int = 2,
        describe_error: Callable[[MedScribeError], tuple[str, str]] | None = None,
    ):
        self.store = store
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="medscribe-job")
        self._describe_error = describe_error or (lambda exc: (INTERNAL_ERROR["code"], INTERNAL_ERROR["message"]))

    def submit(
        self,
        work: Callable[[], dict[str, Any]],
        cleanup: Callable[[], None] = lambda: None,
        max_active: int | None = None,
        owner: str | None = None,
    ) -> Job:
        """Queue `work` as a job. `cleanup` runs exactly once: after the job, on cancellation, or on refusal/failure.

        Raises QueueFullError (nothing queued) if `max_active` unfinished jobs already exist.
        """
        job = self.store.create(max_active=max_active, owner=owner)
        if job is None:
            _safe_cleanup(cleanup)
            raise QueueFullError("Too many pending jobs.")
        try:
            # Run in a copy of the caller's context, so the job's log lines carry the submitting request's id.
            future = self._executor.submit(contextvars.copy_context().run, self._run, job.id, work, cleanup)
        except BaseException:
            self.store.update(job.id, status="failed", error=dict(INTERNAL_ERROR))
            _safe_cleanup(cleanup)
            raise

        def _cleanup_if_cancelled(f: Future[Any]) -> None:
            if f.cancelled():
                _safe_cleanup(cleanup)

        future.add_done_callback(_cleanup_if_cancelled)
        return job

    def run(self, fn: Callable[[], object]) -> Future[object]:
        """Run a plain task (not a job) on the same pool, e.g. the ASR warm-up."""
        return self._executor.submit(fn)

    def shutdown(self, wait: bool = True) -> None:
        """Cancel queued work (its cleanup still runs) and optionally wait for running work."""
        self._executor.shutdown(wait=wait, cancel_futures=True)

    def _run(self, job_id: str, work: Callable[[], dict[str, Any]], cleanup: Callable[[], None]) -> None:
        self.store.update(job_id, status="running")
        try:
            outcome = {"status": "succeeded", "result": work()}
        except MedScribeError as exc:
            code, message = self._describe_error(exc)
            log.warning("Job %s failed: %s", job_id, code)
            outcome = {"status": "failed", "error": {"code": code, "message": message}}
        except Exception as exc:
            log.error("Job %s failed: unexpected %s", job_id, type(exc).__name__)  # type only: text may hold PHI
            outcome = {"status": "failed", "error": dict(INTERNAL_ERROR)}
        finally:
            _safe_cleanup(cleanup)  # before the final status, so a finished job never has files left behind
        self.store.update(job_id, **outcome)


def _safe_cleanup(cleanup: Callable[[], None]) -> None:
    try:
        cleanup()
    except Exception as exc:
        log.error("Job cleanup failed: %s", type(exc).__name__)
