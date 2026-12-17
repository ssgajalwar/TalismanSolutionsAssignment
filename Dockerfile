# syntax=docker/dockerfile:1
# MedScribe API: faster-whisper (CPU) + FastAPI behind gunicorn/uvicorn. Build: `make docker`.
#   docker build -t medscribe .
#   docker build --build-arg WHISPER_MODEL=small --build-arg PRELOAD_MODEL=false -t medscribe:slim .

# ---- builder: resolve the locked dependencies into a virtualenv (api extra only: no mlx, no dev tools)
FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /build
# Dependencies first, so this layer is cached until pyproject.toml or uv.lock change.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --extra api --no-install-project --no-editable
COPY src ./src
RUN uv sync --frozen --extra api --no-editable

# ---- runtime
FROM python:3.12-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Model choice: WHISPER_MODEL is baked in as the default. With PRELOAD_MODEL=true the weights are downloaded into the
# image at build time. With false, mount a volume at /models (HF_HOME) and the first start downloads into it.
ARG WHISPER_MODEL=large-v3
ARG PRELOAD_MODEL=true
ENV WHISPER_MODEL=${WHISPER_MODEL} \
    ASR_BACKEND=faster-whisper \
    ASR_ALLOW_FALLBACK=false \
    WARMUP_ASR=true \
    HF_HOME=/models \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PORT=8000

RUN useradd --system --create-home --uid 10001 medscribe \
    && mkdir /models \
    && chown medscribe /models
COPY --from=builder /opt/venv /opt/venv
COPY gunicorn.conf.py /app/gunicorn.conf.py

USER medscribe
WORKDIR /app
RUN if [ "$PRELOAD_MODEL" = "true" ]; then \
        python -c "import os; from faster_whisper.utils import download_model; download_model(os.environ['WHISPER_MODEL'])"; \
    fi

EXPOSE 8000
# Liveness only (no model or LLM call). /ready is the readiness probe for a load balancer.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ['PORT'], timeout=4)"]

# Configure with environment variables (OPENROUTER_API_KEY, MEDSCRIBE_API_KEYS, ...); never bake them into the image.
CMD ["gunicorn", "-c", "/app/gunicorn.conf.py", "medscribe.api:app"]
