"""gunicorn settings for the MedScribe API: `gunicorn -c gunicorn.conf.py medscribe.api:app`.

Every value can be overridden from the environment (names in the comments), so the Docker image needs no rebuild.
"""

import os

bind = f"0.0.0.0:{os.environ.get('PORT', '8000')}"  # PORT
worker_class = "uvicorn.workers.UvicornWorker"

# One worker by default: the job store, rate limiter and Whisper model live in process memory. Each extra worker
# loads its own model and has its own jobs, so GET /jobs/{id} can reach a worker that never saw the job and the
# rate limit multiplies. Raise WEB_CONCURRENCY only after moving those to shared storage.
workers = int(os.environ.get("WEB_CONCURRENCY", "1"))

# Seconds without a heartbeat before a worker is killed and restarted. The async worker heartbeats from the event
# loop, so this catches a hung loop, not a long request: transcription runs in threads.
timeout = int(os.environ.get("GUNICORN_TIMEOUT", "120"))

# Seconds a worker gets to finish after SIGTERM, before SIGKILL. Shutdown waits for the running job (lifespan
# calls the job runner's shutdown), so this must cover one job: Whisper large-v3 on CPU plus the LLM calls. Queued
# jobs are cancelled. When using `docker stop`, give the container at least this long: `--stop-timeout 600`.
graceful_timeout = int(os.environ.get("GUNICORN_GRACEFUL_TIMEOUT", "600"))

# Idle keep-alive seconds on client connections (a reverse proxy usually holds them open).
keepalive = int(os.environ.get("GUNICORN_KEEPALIVE", "5"))

# Heartbeat files in memory: a disk-backed tmp dir can stall workers in containers (/dev/shm is absent on macOS).
if os.path.isdir("/dev/shm"):
    worker_tmp_dir = "/dev/shm"
accesslog = None  # the app writes its own JSON access line per request (request id, status, duration)
errorlog = "-"
