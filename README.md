# MedScribe: Medical Dictation → SOAP Note

A Python pipeline that:
1. **transcribes** a physician's dictation locally with Whisper (audio never leaves the machine),
2. **structures** the transcript into a SOAP note (Subjective / Objective / Assessment / Plan) using an open-weight LLM, and
3. **validates** the note: it checks that no patient-reported content remains in *Objective* (bonus) and that every statement can be traced back to the transcript.

You can use it through a **Jupyter notebook** (the main deliverable), a **FastAPI** service, or a **CLI** (`medscribe`). All three call the same `src/medscribe` package.

## Architecture

```mermaid
flowchart LR
    audio["Audio file"] --> probe["ffprobe validation<br/>(decodable, duration limit)"]
    subgraph local["Your machine / container: trusted"]
        probe --> asr["Local ASR<br/>mlx-whisper or faster-whisper"]
        asr --> transcript[("Transcript text")]
        transcript --> schema["Schema validation<br/>(Pydantic, one repair attempt)"]
        schema --> val["Validator:<br/>S/O rules + grounding check"]
        val --> out["Outputs: note JSON, Markdown,<br/>validation report with provenance"]
    end
    subgraph remote["Configured LLM endpoint: leaves the machine"]
        llm["SOAP LLM<br/>OpenRouter or self-hosted vLLM"]
        judge["Optional S/O judge LLM<br/>(same endpoint)"]
    end
    transcript -- "transcript text only" --> llm
    llm -- "structured SOAP JSON" --> schema
    val -. "Objective items, only if USE_JUDGE" .-> judge
    judge -. "labels" .-> val
```

The trust boundary is the call to the LLM endpoint. What crosses it is transcript text (and, for the optional judge,
the text and source quotes of Objective items); **audio never crosses it**. With the default OpenRouter setup the
endpoint is a third party (see [Privacy](#privacy)); with a self-hosted vLLM server on your network the boundary
coincides with your own infrastructure. The ASR, schema validation and S/O/grounding checks run locally.

## Deliverables

| File | Contents |
|---|---|
| `notebooks/soap_pipeline.ipynb` | End-to-end walkthrough: load audio → transcribe → generate SOAP → validate → save |
| `outputs/transcript_raw.txt` | Verbatim transcript |
| `outputs/transcript_segments.json` | Transcript with timestamps, model and timing metadata |
| `outputs/soap_note.json` | Final SOAP note (JSON), including provenance (models, prompt hash, audio hash, timestamps) |
| `outputs/soap_note.md` | Final SOAP note (Markdown) |
| `outputs/validation_report.json` | Audit log for each Subjective/Objective decision and the grounding check |
| `outputs/soap_note_llm_raw.json` | The LLM's output before correction, kept for comparison |

The committed `outputs/` and the notebook's saved cell outputs come from one real run on `data/sample_dictation.mp3`
(`WHISPER_MODEL=large-v3-turbo`, `meta-llama/llama-3.3-70b-instruct` via OpenRouter, prompt version 4). Re-running
regenerates them.
| `docs/decisions/` | Architecture decision records (local ASR, ASR backend, open-weight LLM, S/O policy) |
| `docs/model-selection.md` | Model comparison table (placeholder until `make eval` has been run, see [Evaluation](#evaluation)) |

## Quickstart

Requirements: **Python 3.10+** (developed on 3.12) and **ffmpeg/ffprobe** (`brew install ffmpeg` / `apt install ffmpeg`).

```bash
# with uv (recommended): installs the locked dependencies and all extras (mlx on Apple Silicon, api, notebook, dev tools)
make setup                         # = uv sync --frozen --all-extras
source .venv/bin/activate

# or plain pip
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt    # includes the package (-e .)

cp .env.example .env               # then set OPENROUTER_API_KEY (and MEDSCRIBE_API_KEYS for the API)
```

The first transcription downloads the Whisper large-v3 weights (about 3 GB) from Hugging Face. After that it runs offline.

**On a laptop with 8 GB of RAM, use the turbo model:** `WHISPER_MODEL=large-v3-turbo` (set it in `.env`). On the 13.75-minute
sample it took about 3 minutes with turbo, against about 35 minutes with large-v3 on the same machine (which was swapping
to disk), and the two transcripts agree on 95.6% of words (differences are mostly "um"/"uh" fillers).

**Notebook**
```bash
jupyter notebook notebooks/soap_pipeline.ipynb      # Run All
make notebook                                       # the same notebook against a stub LLM: no key, no network
```

**CLI** (`medscribe <command> --help` lists the flags)
```bash
medscribe transcribe [--audio F] [--model M] [--backend B] [--stem S]   # Part A only
medscribe run [--audio F | --transcript T] [--no-judge]                 # A + B end to end
medscribe soap --transcript outputs/transcript_raw.txt [--no-judge]     # B only (reuse a transcript)
medscribe serve [--host H] [--port P] [--workers N]                     # the API with uvicorn (development)
```
With no `--audio`, the CLI uses `AUDIO_FILE` (default `data/sample_dictation.mp3`). Outputs go to `OUTPUT_DIR`.

**API**
```bash
make serve                                   # medscribe serve: http://127.0.0.1:8000, interactive docs at /docs
export KEY=...   # one of MEDSCRIBE_API_KEYS (auth is required; MEDSCRIBE_AUTH_DISABLED=true for local dev only)
# Preferred flow: upload, then poll
curl -H "X-API-Key: $KEY" -F file=@data/sample_dictation.mp3 http://127.0.0.1:8000/jobs   # -> {"job_id", "status", "status_url"}
curl -H "X-API-Key: $KEY" http://127.0.0.1:8000/jobs/<job_id>                              # queued | running | succeeded | failed
# Synchronous alternatives
curl -H "X-API-Key: $KEY" -F file=@data/sample_dictation.mp3 http://127.0.0.1:8000/transcribe
curl -X POST http://127.0.0.1:8000/soap -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
     -d '{"transcript": "Patient is a 45-year-old male ..."}'
```

| Endpoint | Input | Output |
|---|---|---|
| `GET /health` | none | liveness: status, version, configured models (no external calls) |
| `GET /ready` | none | 200 when the LLM endpoint answers (and, with `WARMUP_ASR=true`, the Whisper model is loaded), else 503 with `checks` |
| `POST /jobs` | audio file (multipart), optional `use_judge` form field | 202 `{job_id, status, status_url}`; ASR then SOAP run in the background; 503 `queue_full` past `MAX_PENDING_JOBS` |
| `GET /jobs/{id}` | none | job status, then `{transcript, soap}` or a safe error; results expire after `JOB_TTL_SECONDS` |
| `POST /transcribe` | audio file (multipart) | transcript + segments + timing (synchronous) |
| `POST /soap` | `{"transcript": str, "use_judge": bool}` | SOAP note JSON + Markdown + validation report |

All endpoints except `/health`, `/ready` and the docs need `X-API-Key` (401 `unauthorized`; 503 `auth_not_configured`
when no keys are set) and are rate limited per key (`RATE_LIMIT_PER_MINUTE`, 429 `rate_limited` with `Retry-After`;
the counter is per process, so several workers need a shared store such as Redis). Every response carries
`X-Request-ID`; logs are JSON lines (`ts, level, logger, msg, request_id` plus whitelisted fields such as `stage`,
`duration_ms`, `status_code`), with one access line per request and one line per stage (`asr`, `llm_generate`,
`validate`, `total`). Request bodies over the 200 MB upload cap are refused with 413 before they are read. Uploads are
probed with ffprobe: undecodable files are rejected (415) and audio longer than `MAX_AUDIO_SECONDS` gets 413
`audio_too_long`. `POST /soap` rejects transcripts over `MAX_TRANSCRIPT_CHARS`. `/transcribe` and `/jobs` share one
pool of `ASR_WORKERS` transcription slots.

**Make targets** (`make help`): `setup`, `lint`, `typecheck`, `test` (unit tests, no network or models; the LLM is
stubbed; 85% coverage gate), `integration`, `notebook`, `eval`, `eval-asr`, `eval-soap`, `serve`, `docker`.

## Configuration

Every setting is an environment variable (or a line in `.env`); empty values mean "use the default". Invalid values
make startup fail with a message naming the variable. `.env.example` lists all of them.

| Variable | Default | Meaning |
|---|---|---|
| `OPENROUTER_API_KEY` | (empty) | API key for the LLM endpoint. Required to generate notes (with a self-hosted endpoint that needs none, set any non-empty value). |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | OpenAI-compatible base URL of the LLM endpoint. |
| `LLM_MODEL` | `meta-llama/llama-3.3-70b-instruct` | Model id sent to the endpoint for SOAP generation. |
| `OPEN_WEIGHTS_ONLY` | `true` | Refuse to start if `LLM_MODEL` or `JUDGE_MODEL` is not in the open-weight allowlist (`config.OPEN_WEIGHT_PATTERNS`). |
| `JUDGE_MODEL` | `LLM_MODEL` | Model for the S/O judge. |
| `USE_JUDGE` | `true` | Run the LLM S/O judge by default; a request or `--no-judge` can override. When off, the report says `judge_skipped_reason`. |
| `OPENROUTER_ZDR` | `false` | Add `zdr: true` to the provider preferences so OpenRouter only routes to zero-data-retention endpoints. |
| `LLM_TIMEOUT_S` | `120` | Seconds per LLM request (> 0). |
| `LLM_MAX_RETRIES` | `2` | SDK retries on 429/5xx/connection errors (0-10). |
| `LLM_CONTEXT_TOKENS` | `32000` | Model context window (min 8192). The transcript budget is this minus prompt overhead and completion reserve; longer transcripts are split by encounter. |
| `MAX_CHUNKS` | `8` | A transcript needing more chunks than this is rejected instead of fanning out LLM calls (1-100). |
| `MAX_TRANSCRIPT_CHARS` | `100000` | `POST /soap` rejects longer transcripts (about 28k tokens). Raise together with `LLM_CONTEXT_TOKENS`. |
| `MAX_AUDIO_SECONDS` | `1800` | Uploads longer than this are rejected with 413 `audio_too_long`. |
| `ASR_BACKEND` | `auto` | `auto`, `mlx` or `faster-whisper`. `auto` = mlx on Apple Silicon if installed, else faster-whisper. |
| `ASR_ALLOW_FALLBACK` | `true` | If `ASR_BACKEND=mlx` is unavailable use faster-whisper (logged and recorded in provenance); `false` makes it an error. |
| `WHISPER_MODEL` | `large-v3` | `tiny`, `small`, `medium`, `large-v3`, `large-v3-turbo`, or another repo/model name the backend accepts. |
| `AUDIO_FILE` | `data/sample_dictation.mp3` | Default audio for the CLI and notebook. |
| `DATA_DIR` | `data` | Data directory (relative paths resolve against the project root). |
| `OUTPUT_DIR` | `outputs` | Where the CLI and notebook write results. |
| `JOB_TTL_SECONDS` | `3600` | Finished job results (transcript + note) are deleted this long after the job ends. |
| `ASR_WORKERS` | `1` | Concurrent transcriptions, shared by `/jobs` and `/transcribe` (1-16). Above 1 only if the backend tolerates concurrent calls on one model. |
| `JOB_WORKERS` | `2` | Job threads (1-64). More than `ASR_WORKERS` lets one job's LLM step overlap the next job's ASR. |
| `MAX_PENDING_JOBS` | `8` | Queued + running jobs; past this `POST /jobs` answers 503 `queue_full` with `Retry-After`, before the upload is written to disk. |
| `WARMUP_ASR` | `false` | `true` loads Whisper at startup (in the background) and gates `/ready` on it; `false` loads lazily on the first transcription and `/ready` does not gate on it. Set it to `true` whenever `/ready` decides whether traffic is routed (the Docker image does). |
| `MEDSCRIBE_API_KEYS` | (empty) | Comma-separated keys accepted in `X-API-Key`, each at least 16 characters (startup fails otherwise; e.g. `python -c "import secrets; print(secrets.token_urlsafe(32))"`). With none set, protected endpoints answer 503 `auth_not_configured`. |
| `MEDSCRIBE_AUTH_DISABLED` | `false` | `true` turns authentication off. Local development only. |
| `RATE_LIMIT_PER_MINUTE` | `30` | Requests per key per fixed one-minute window, counted per process. |

Process-level variables for gunicorn are listed under [Serving in production](#serving-in-production).

## Evaluation

This repository contains the evaluation harness but **no evaluation results yet**: nothing in this README is a
measured number, and none will be added by hand. Results come from `make eval` (details in `eval/README.md`):

| Check | Command | What you must supply | Cost |
|---|---|---|---|
| E1 WER/CER of `large-v3` and `large-v3-turbo`, with and without the vocabulary prompt | `make eval-asr` | `eval/reference_transcript.txt`: the pipeline's transcript of `data/sample_dictation.mp3`, corrected by hand against the audio | local only (loads Whisper) |
| E2 medical-term recall | `make eval-asr` | `eval/medical_terms.txt`: the clinically important terms from the corrected reference (the shipped file has none, so recall prints `n/a`) | local only |
| E3 SOAP placement accuracy, S→O leak before/after the validator, grounding failure rate, latency, injection case | `make eval-soap` | `OPENROUTER_API_KEY` | **paid** LLM calls (about 2 per case per model with the judge; start with `python -m eval.soap_eval --limit 2`) |
| E4 model comparison | `python -m eval.compare_models` after `make eval-soap` | the E3 results | none; writes `docs/model-selection.md` |

`make eval` runs `eval-asr` then `eval-soap`. E3 uses 17 synthetic cases (`eval/soap_cases.jsonl`, invented
patients). The scoring code is unit-tested (`tests/test_eval.py`). Once the runs exist, their output is the source for
any figures; see [docs/model-selection.md](docs/model-selection.md) for the model comparison.

## Design choices

### Speech-to-text: local Whisper large-v3 (ADRs 0001, 0002)
- **Privacy:** the assignment prefers local models. Audio is decoded and transcribed on the machine.
- **Backend:** on Apple Silicon, **mlx-whisper** runs on the GPU and is much faster than faster-whisper, which only uses the CPU on a Mac. On Linux, NVIDIA or Intel machines, **faster-whisper** (CTranslate2, int8 on CPU or fp16 on CUDA, with built-in Silero VAD) is used automatically. Switch with `ASR_BACKEND`.
- **Model:** large-v3 gives the best accuracy on rare medical terms among open Whisper checkpoints. `large-v3-turbo` is roughly 5× faster with slightly lower accuracy and can be selected with `WHISPER_MODEL`.
- **Medical accuracy without editing the transcript:**
  - `initial_prompt` contains a generic clinical-dictation passage full of drug, anatomy and lab terms, which biases spelling.
  - `temperature=0` makes decoding deterministic.
  - `condition_on_previous_text=False` and a silence-hallucination threshold prevent the repetition and invented-text failures Whisper is known for on long recordings.
  - The raw transcript is never post-edited by an LLM, so it stays verbatim.

### SOAP structuring: LLM via OpenRouter (ADR 0003)
- **Why an API:** a capable local LLM does not fit in the 8 GB RAM of the development machine, which the assignment allows for.
- **Privacy mitigations:**
  - The default model is **open-weight** (Llama 3.3 70B Instruct), so production can self-host it by pointing `OPENROUTER_BASE_URL` and `LLM_MODEL` at a vLLM server (see [Self-hosted LLM](#self-hosted-llm-vllm)).
  - Requests use OpenRouter's `provider.data_collection = "deny"`.
  - `OPENROUTER_ZDR=true` restricts routing to zero-data-retention endpoints.
- **Structured output:** the call first tries strict JSON-schema output, generated from the Pydantic schema and routed only to providers that support it. If that is rejected (HTTP 400, or 404 when no provider supports it) it falls back to JSON mode. The result is always validated with Pydantic, and on a mismatch the model gets one repair attempt with the validation error.

### Prompt engineering
- **Sections are defined by information source:** what the patient reports goes in S, what the clinician observed or measured goes in O. Defining sections by topic doesn't work, because "pain" can belong in either.
- **Explicit rules for the common confusions:**
  - a pain score is S
  - tenderness found on exam is O
  - medications already taken are S, new ones are P
  - tests with results are O, tests ordered are P
  - vitals taken at home are S, vitals taken in clinic are O
- **Faithfulness:** no inference and no invented normal findings. An empty section stays an empty list. Numbers, laterality and doses are copied exactly.
- **Traceability:** every item carries a verbatim `source_quote`.
- **One-shot example:** the assignment's own knee example shows the expected style.
- **Multiple patients:** a dictation covering several patients produces one encounter per patient.
- **Dictations and conversations (D10):** Whisper gives no speaker labels, so for a doctor-patient conversation the model infers the speaker from question/answer structure. A patient's answer to a history question and review-of-systems negatives are S (pertinent negatives); a finding elicited during the exam (the clinician directs a maneuver, the patient says "that hurts") is O even though the patient voices it.

### Bonus: Subjective vs. Objective check (ADR 0004)
Each Objective item is checked against three signals:
1. **The generator's own label** (`basis` field).
2. **Deterministic rules:**
   - reporting verbs (reports, states, denies, complains of …)
   - patient-rated scales (n/10, "rates the pain")
   - history cues
   - home measurements
3. **An independent LLM judge:** a short, separate classification prompt. It sees each item's quote plus ±2 sentences of the surrounding transcript, so it can tell an exam maneuver the patient answers ("press here" - "that hurts": O) from the patient's answer to a history question ("any swelling?" - "no": S).

The judge alone never moves an item: on the real sample (a doctor-patient consultation) it once moved correct exam findings to Subjective (D9), so it must agree with a second signal.

| Signals | Action |
|---|---|
| A high-precision rule (n/10 score, home reading) fires | **Moved to Subjective** |
| Judge says patient-reported **and** the generator label or a rule agrees | **Moved to Subjective** |
| Judge says patient-reported, nothing else agrees | **Kept, flagged for review** |
| Generator label or a rule says patient-reported, the judge disagrees | **Kept, flagged for review** |
| A rule fires, the judge ran but returned no verdict for the item | **Kept, flagged for review** |
| Generator label says patient-reported, the judge returned no verdict | Moved to Subjective |
| No judge ran (disabled or failed): generator label or any rule says patient-reported | Moved to Subjective |
| Nothing says patient-reported | Kept |

Every decision is written to `validation_report.json`. A separate **grounding check** fuzzy-matches each `source_quote` against the transcript and flags anything it can't find as a possible hallucination. The notebook also shows the check working on a deliberately corrupted note.

## Self-hosted LLM (vLLM)

The default model is open-weight, so the SOAP and judge calls can go to a server inside your network instead of
OpenRouter. Configuration only:

```bash
OPENROUTER_BASE_URL=http://vllm-host:8000/v1       # vLLM's OpenAI-compatible server
OPENROUTER_API_KEY=anything                        # must be non-empty (the client refuses an empty key); vLLM ignores it unless started with --api-key
LLM_MODEL=meta-llama/Llama-3.3-70B-Instruct        # the model name vLLM serves (see GET /v1/models)
# JUDGE_MODEL defaults to LLM_MODEL
```

`OPEN_WEIGHTS_ONLY=true` still applies to the names you set, and the allowlist matches by family prefix
(`meta-llama/`, `qwen/qwen...-<n>b`, `google/gemma-`, ...) case-insensitively, so Hugging Face style ids such as the
one above pass. A model name outside the allowlist needs `OPEN_WEIGHTS_ONLY=false` (or a new entry in
`OPEN_WEIGHT_PATTERNS`). No code changes are needed to point the client elsewhere, and `/ready` only calls
`GET /v1/models`, which vLLM serves.

**Caveats, not verified against a real vLLM server in this project:**
1. OpenRouter's `provider` routing preferences (`data_collection`, `zdr`, `require_parameters`) are sent only when
   the host of `OPENROUTER_BASE_URL` is `openrouter.ai` (or a subdomain); a vLLM server gets a plain OpenAI request.
2. `response_format` of type `json_schema` (strict), falling back to `json_object` if the endpoint answers HTTP 400
   (or 404 on the schema attempt: OpenRouter's "no endpoints found" when no provider supports strict schemas).
   Whether vLLM enforces the schema depends on its version and guided-decoding backend; if it does not support
   it, the 400 fallback and the Pydantic validation with one repair attempt cover that, at the cost of more retries.

Privacy settings (`data_collection`, `OPENROUTER_ZDR`) have no effect on a self-hosted server: there the guarantee is
that the transcript text never leaves your network. Try the endpoint with `POST /soap` on a synthetic transcript before routing real data to it.

## Serving in production

**Developer tasks** (`make help`): `setup`, `lint`, `typecheck`, `test` (unit tests with the 85% coverage gate),
`integration` (real faster-whisper `tiny` on a 10 s clip), `notebook` (notebook against a stub LLM, no key needed),
`eval-asr`, `eval-soap` (paid LLM calls), `serve`, `docker`. CI (`.github/workflows/ci.yml`) runs lint, typecheck, test,
integration and notebook as separate jobs.

**Docker**
```bash
make docker                                   # docker build -t medscribe .  (bakes in large-v3 weights, ~3 GB)
docker run --rm -p 8000:8000 --stop-timeout 600 \
  -e OPENROUTER_API_KEY=... -e MEDSCRIBE_API_KEYS=<key1>,<key2> medscribe
curl http://127.0.0.1:8000/health             # 200; /ready turns 200 once the model is loaded and the LLM answers
```
Build options: `--build-arg WHISPER_MODEL=small` picks the model; `--build-arg PRELOAD_MODEL=false` skips the download, and
you then mount a volume at `/models` (`-v medscribe-models:/models`) so the weights are fetched once and kept. The image
runs as a non-root user, uses the CPU backend (`ASR_BACKEND=faster-whisper`) and sets `WARMUP_ASR=true`, so `/ready`
stays 503 until the model is loaded. Never put secrets in the image: pass them with `-e` / `--env-file`.

**Process settings** (`gunicorn.conf.py`, gunicorn with `uvicorn.workers.UvicornWorker`; override with environment variables):

| Setting | Default | Meaning |
|---|---|---|
| `WEB_CONCURRENCY` | 1 | Worker processes. Keep 1: the job store, rate limiter and Whisper model are per process, so with N workers a job id may reach a worker that never saw it and the rate limit becomes N times larger. Scale by adding containers only behind sticky routing, or after moving jobs and limits to shared storage. |
| `GUNICORN_TIMEOUT` | 120 | Seconds without a worker heartbeat before the worker is restarted (detects a hung event loop; long transcriptions run in threads and do not trigger it). |
| `GUNICORN_GRACEFUL_TIMEOUT` | 600 | Seconds a worker has to finish after SIGTERM. Shutdown waits for the running job and cancels queued ones, so this must cover one job; give `docker stop` at least as long (`--stop-timeout 600`). |
| `GUNICORN_KEEPALIVE` | 5 | Idle keep-alive seconds. |
| `PORT` | 8000 | Listen port (also used by the `HEALTHCHECK`). |

For local development `medscribe serve` (uvicorn, 1 worker, 127.0.0.1) is enough.

## Privacy

- **Audio stays local.** ASR runs in process; only the transcript text is sent to the LLM endpoint (no audio, no file names).
- **LLM provider.** By default the transcript goes to OpenRouter and the provider it routes to. Requests set
  `provider.data_collection = "deny"` (no storing or training on prompts) and `OPENROUTER_ZDR=true` restricts routing
  to zero-data-retention endpoints. These are routing preferences, not a legal agreement: for real patient data use
  a provider under a data-processing agreement, or the [self-hosted path](#self-hosted-llm-vllm).
- **No PHI in logs or errors.** Logs are JSON lines with a whitelist of fields (ids, stage, durations, model name,
  token counts, error type). Prompts, transcripts, completions and exception text are not logged; job errors carry a
  code and a fixed message. The judge's failure is reported as an exception type only.
- **No retention beyond need.** Uploaded audio is written to a temporary directory and deleted when the request or job
  ends (including on failure and cancellation). Finished job results (transcript and note) are held in memory and
  deleted `JOB_TTL_SECONDS` after the job ends. Nothing is written to a database. The CLI and notebook do write
  transcripts and notes to `OUTPUT_DIR`: treat that directory as PHI, and note that the files in `outputs/` here come
  from the sample dictation.
- **Secrets** are never baked into the Docker image; API keys are compared with a constant-time check.
- **Human review.** Output is a draft: a clinician must review it before it is signed.

## Limitations

- **Jobs are in memory.** Restarting the process loses queued and finished jobs. The `JobStore` interface exists so a
  Redis store can replace it; there is none yet.
- **Single process.** Job store, rate limiter and Whisper model are per process, so keep `WEB_CONCURRENCY=1` (see [Serving in production](#serving-in-production)).
  The rate limit is a per-process fixed window, not a global one.
- **Token counts are a heuristic** (characters per token), not the model's tokenizer; keep `LLM_CONTEXT_TOKENS`
  conservative.
- **The encounter splitter is heuristic.** Transcripts over the context budget are split on cue phrases and sentence
  boundaries without an LLM call; a missed boundary can put two patients in one chunk, and a hard split can cut an encounter in two.
- **The judge is optional and an LLM:** it and the generator can both be wrong. With `USE_JUDGE=false` (or when it
  fails) only the rules and the generator's label are used, which are English regexes.
- **Grounding is fuzzy matching.** The 92 threshold for short quotes is tight: a faithful short quote can be flagged
  after an ASR variation (false positive). Ungrounded items are reported, not removed.
- **English only; no speaker diarization.** Doctor-patient conversations are supported through prompt-level
  speaker inference (question/answer structure, D10), not diarization: Whisper output has no speaker labels, and
  pyannote needs a Hugging Face token and more RAM than the 8 GB development machine has. Misattributed speakers
  remain possible; the S/O validator and clinician review are the backstops.
- Whisper may still mis-spell rare drug or proper names. Low-confidence segments (`avg_logprob`) are kept in
  `transcript_segments.json` for review. It also tends to drop filler words ("um", "uh"), so the output is verbatim in
  content but not fully disfluency-verbatim.
- **No measured accuracy yet** (see [Evaluation](#evaluation)); E2 term recall and E3 placement scores are pending.
- **The LLM can still merge or drop facts.** Prompt version 4 asks for every history item, one per fact; a first version
  dropped most history (13 of 37 items) and a second merged "no smoking/marijuana" with the alcohol answer. The
  grounding check cannot catch a merge whose quote exists in the transcript, so a clinician must review the note.
- **The S/O judge is not stable on borderline answers.** Across runs on the sample, patient answers to "do you see X?"
  about an exam finding were kept in Objective (0 moved) in one run and moved to Subjective (2 moved, 7 flagged) in
  another. Moves and flags are always listed in `validation_report.json` and in the note's Validation footer.
- The mlx backend is not exercised by CI; the Docker image uses the CPU backend, which is slow for `large-v3`.

## Scaling

- **Today:** one process, `ASR_WORKERS=1` transcription slot, `JOB_WORKERS=2` job threads, a bounded queue
  (`MAX_PENDING_JOBS`) that answers 503 instead of growing, and a graceful shutdown that waits for the running job.
  This is sized for a single clinic, not a fleet.
- **More throughput on one node:** raise `ASR_WORKERS` only if the backend is safe for concurrent calls on a shared
  model; run `large-v3` on a GPU (faster-whisper picks CUDA automatically) or use `large-v3-turbo`.
- **More nodes:** move the job store and rate limiter to shared storage (Redis) behind the `JobStore` interface,
  then run several containers. Until then, add containers only behind sticky routing.
- **ASR workers:** separate GPU workers behind a queue (Celery, RQ or SQS) for batch transcription; VAD-based
  chunking so one long file can be split across workers. None of this exists yet.
- **LLM:** a self-hosted vLLM server inside the network (above) removes the third party; requests are already
  independent, so it can be shared by several MedScribe instances. Long dictations are split per encounter up to
  `MAX_CHUNKS`.
- **Not built:** diarization (WhisperX + pyannote), prompt caching, fine-tuning Whisper on in-domain audio,
  de-identification before the LLM call, encryption at rest for `OUTPUT_DIR`.

## Project layout

```
src/medscribe/
  config.py       Settings (env vars / .env), open-weight allowlist
  audio.py        ffmpeg decode to 16 kHz mono, ffprobe check
  vocab.py        medical vocabulary prompt for Whisper
  transcribe.py   Transcriber: mlx-whisper / faster-whisper backends, fallback rules
  prompts.py      SOAP system prompt, one-shot example, S/O judge prompt
  schema.py       Pydantic SOAP schema (+ strict JSON-schema export)
  llm.py          OpenAI-compatible client: structured output, JSON fallback, privacy routing
  soap.py         transcript -> chunking -> validated SOAPResult (with provenance)
  validators.py   grounding check + Subjective/Objective enforcement
  provenance.py   models, prompt hash, audio hash and timestamps recorded with each note
  render.py       Markdown rendering
  jobs.py         in-memory job store and executor
  logging_setup.py JSON logs with a field whitelist, request ids
  errors.py       error types with safe messages
  api.py          FastAPI app
  cli.py          `medscribe` command (transcribe | soap | run | serve)
tests/            pytest suite (stub LLM, no network)
eval/             evaluation harness (see eval/README.md)
docs/decisions/   ADRs
notebooks/        deliverable notebook
```
