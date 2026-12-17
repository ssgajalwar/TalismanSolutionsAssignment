# MedScribe developer tasks. `make help` lists them. Tools come from .venv (created by `make setup`).
VENV ?= .venv
PY := $(VENV)/bin/python
STUB_PORT ?= 8765
NB_OUT_DIR ?= outputs/ci-notebook

.PHONY: help setup test lint typecheck integration notebook eval eval-asr eval-soap serve docker

help:
	@echo "setup        install locked dependencies and all extras with uv"
	@echo "lint         ruff check + ruff format --check"
	@echo "typecheck    mypy --strict on src/"
	@echo "test         unit tests with the coverage gate"
	@echo "integration  real faster-whisper tiny on a 10 s clip (downloads ~75 MB once)"
	@echo "notebook     run the notebook end to end against a stub LLM (no key, no network)"
	@echo "eval         eval-asr + eval-soap"
	@echo "eval-asr     WER/CER of Whisper models (needs eval/reference_transcript.txt)"
	@echo "eval-soap    SOAP placement scores: PAID LLM calls via OpenRouter"
	@echo "serve        run the API with uvicorn on 127.0.0.1:8000"
	@echo "docker       build the image"

setup:
	uv sync --frozen --all-extras

lint:
	$(VENV)/bin/ruff check .
	$(VENV)/bin/ruff format --check .

typecheck:
	$(VENV)/bin/mypy

# The coverage gate (fail_under in pyproject.toml) only applies when --cov is passed.
test:
	$(PY) -m pytest --cov=medscribe --cov-report=term-missing

integration:
	$(PY) -m pytest -m integration tests/integration

# Starts tests/stub_llm_server.py, points the LLM client at it with a dummy key (environment variables take
# precedence over .env), and executes the notebook into a temp dir. Notebook outputs go to NB_OUT_DIR, removed after.
notebook:
	@set -e; \
	$(PY) tests/stub_llm_server.py --port $(STUB_PORT) & stub=$$!; \
	nb_tmp=$$(mktemp -d); \
	trap 'kill $$stub 2>/dev/null; rm -rf "$$nb_tmp" "$(NB_OUT_DIR)"' EXIT; \
	tries=0; \
	until $(PY) -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$(STUB_PORT)/v1/models')" 2>/dev/null; do \
	    kill -0 $$stub 2>/dev/null || { echo "notebook: stub LLM server exited (port $(STUB_PORT) in use?)" >&2; exit 1; }; \
	    tries=$$((tries + 1)); \
	    [ $$tries -lt 50 ] || { echo "notebook: stub LLM server not ready after 50 tries (~10 s)" >&2; exit 1; }; \
	    sleep 0.2; \
	done; \
	OPENROUTER_BASE_URL=http://127.0.0.1:$(STUB_PORT)/v1 OPENROUTER_API_KEY=dummy \
	ASR_BACKEND=faster-whisper WHISPER_MODEL=tiny OUTPUT_DIR=$(NB_OUT_DIR) \
	$(VENV)/bin/jupyter nbconvert --to notebook --execute notebooks/soap_pipeline.ipynb \
	    --output-dir "$$nb_tmp" --output executed.ipynb

eval: eval-asr eval-soap

eval-asr:
	$(PY) -m eval.asr_eval

eval-soap:
	$(PY) -m eval.soap_eval

serve:
	$(VENV)/bin/medscribe serve

docker:
	docker build -t medscribe .
