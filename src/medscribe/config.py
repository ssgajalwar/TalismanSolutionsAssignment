"""Central configuration, loaded from environment variables / a `.env` file.

Every tunable lives here so the notebook and CLI never hard-code model names or keys.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# Open-weight model families on OpenRouter (weights are publicly downloadable, so the same model can be
# self-hosted later with vLLM/Ollama). Proprietary tiers that share a vendor prefix, such as
# qwen "max/plus/flash" or Mistral Medium/Large, are deliberately NOT matched.
OPEN_WEIGHT_PATTERNS = [
    r"^meta-llama/",
    r"^deepseek/",
    r"^openai/gpt-oss-",
    r"^google/gemma-",
    r"^mistralai/(mistral-small|mistral-nemo|mixtral|mistral-7b|ministral|devstral-small|magistral-small)",
    r"^qwen/qwen[\d.]*-(?:next-)?\d+b",  # sized Qwen checkpoints, e.g. qwen3-32b, qwen3.5-397b-a17b
    r"^qwen/qwen-2\.5-\d+b",
    r"^microsoft/phi-",
    r"^nvidia/",
    r"^allenai/",
    r"^moonshotai/kimi-k2",
    r"^z-ai/glm-",
]


def is_open_weight(model_id: str) -> bool:
    model_id = model_id.split(":")[0].lower()  # ignore routing suffixes such as :free / :batch
    return any(re.match(p, model_id) for p in OPEN_WEIGHT_PATTERNS)


MIN_API_KEY_CHARS = 16  # MEDSCRIBE_API_KEYS: shorter keys are guessable


class ConfigError(ValueError):
    """Invalid configuration; the message names each offending environment variable."""


class Settings(BaseSettings):
    """Typed settings read from the environment / `.env`; field `x_y` <- env var `X_Y` (case-insensitive).

    Empty environment values mean "use the default" (so `.env.example` can ship `JUDGE_MODEL=`).
    Construction has no side effects: call `ensure_dirs()` before writing outputs.
    """

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_ignore_empty=True, extra="ignore", frozen=True, populate_by_name=True
    )

    # --- Paths (relative values resolve against the project root) ---
    data_dir: Path = PROJECT_ROOT / "data"
    output_dir: Path = PROJECT_ROOT / "outputs"
    audio_file: Path = PROJECT_ROOT / "data/sample_dictation.mp3"

    # --- Speech-to-text ---
    # "auto" -> mlx on Apple Silicon, faster-whisper elsewhere.
    asr_backend: Literal["auto", "mlx", "faster-whisper"] = "auto"
    whisper_model: str = "large-v3"
    # If mlx is unavailable, use faster-whisper (reported, never silent) instead of failing when ASR_BACKEND=mlx.
    asr_allow_fallback: bool = True

    # --- LLM (OpenRouter, OpenAI-compatible) ---
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    llm_model: str = "meta-llama/llama-3.3-70b-instruct"
    # Run the LLM Subjective/Objective judge by default; callers may override per request.
    use_judge: bool = True
    # Separate (optionally cheaper) model for the Subjective/Objective judge; defaults to llm_model.
    judge_model: str = ""
    # Refuse to call any model that is not open-weight (see OPEN_WEIGHT_PATTERNS).
    open_weights_only: bool = True
    # Zero-data-retention routing: only providers that do not retain prompts.
    openrouter_zdr: bool = False
    llm_timeout_s: float = Field(default=120, gt=0)
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    # Model context window (tokens). The transcript budget is this minus prompt overhead and completion reserve.
    llm_context_tokens: int = Field(default=32000, ge=8192)
    # A transcript needing more chunks than this is rejected (InputError) instead of fanning out LLM calls.
    max_chunks: int = Field(default=8, ge=1, le=100)

    # Input limits (API). 100_000 chars ~ 28k tokens at ~3.5 chars/token: the 32k default context window minus
    # ~4k for the prompt and completion reserve. Raise it together with LLM_CONTEXT_TOKENS.
    max_transcript_chars: int = Field(default=100_000, ge=1)
    max_audio_seconds: float = Field(default=1800, gt=0)

    # --- Jobs / readiness (API) ---
    # Finished job results (transcript + note: patient data) are deleted this long after the job finishes.
    job_ttl_seconds: float = Field(default=3600, gt=0)
    # Concurrent transcriptions: a semaphore shared by jobs and /transcribe (one model in memory). Above 1 only
    # if the ASR backend tolerates concurrent calls on a shared model.
    asr_workers: int = Field(default=1, ge=1, le=16)
    # Job threads. More than asr_workers lets one job's LLM step overlap the next job's ASR.
    job_workers: int = Field(default=2, ge=1, le=64)
    # Unfinished (queued + running) jobs; past this POST /jobs answers 503 before writing the upload to disk.
    max_pending_jobs: int = Field(default=8, ge=1)
    # true: load the Whisper weights at startup (in the background) and gate /ready on it.
    # false: the model loads on the first transcription; /ready reports the ASR check as "lazy" (not gating).
    warmup_asr: bool = False

    # --- API authentication / rate limiting ---
    # Accepted `X-API-Key` values, comma-separated (MEDSCRIBE_API_KEYS=key1,key2). Auth is REQUIRED: with no keys,
    # protected endpoints answer 503 auth_not_configured unless MEDSCRIBE_AUTH_DISABLED=true (local dev only).
    api_keys: Annotated[frozenset[str], NoDecode] = Field(
        default=frozenset(), validation_alias="MEDSCRIBE_API_KEYS", repr=False
    )
    auth_disabled: bool = Field(default=False, validation_alias="MEDSCRIBE_AUTH_DISABLED")
    # Requests per API key per fixed one-minute window. Counted per process: with several workers each one
    # counts separately (a shared store such as Redis is needed for a global limit).
    rate_limit_per_minute: int = Field(default=30, ge=1)

    @field_validator("api_keys", mode="before")
    @classmethod
    def _split_keys(cls, v: str | Iterable[str]) -> frozenset[str]:
        if isinstance(v, str):
            v = v.split(",")
        keys = frozenset(k.strip() for k in v if k and k.strip())
        short = sum(len(k) < MIN_API_KEY_CHARS for k in keys)
        if short:  # never echo the key itself
            raise ValueError(f"{short} key(s) shorter than {MIN_API_KEY_CHARS} characters; use long random keys")
        return keys

    @field_validator("data_dir", "output_dir", "audio_file")
    @classmethod
    def _resolve_path(cls, v: Path) -> Path:
        return PROJECT_ROOT / v

    @model_validator(mode="after")
    def _check_models(self) -> Settings:
        if not self.judge_model:
            object.__setattr__(self, "judge_model", self.llm_model)
        if self.open_weights_only:
            for name in ("llm_model", "judge_model"):
                model = getattr(self, name)
                if not is_open_weight(model):
                    raise ValueError(
                        f"{name.upper()}={model!r} is not in the open-weight allowlist. Choose an "
                        f"open-weight model or set OPEN_WEIGHTS_ONLY=false."
                    )
        return self

    def ensure_dirs(self) -> None:
        """Create the output directory. Call explicitly before writing outputs."""
        self.output_dir.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    try:
        return Settings()
    except ValidationError as e:
        problems = []
        for err in e.errors():
            msg = err["msg"].removeprefix("Value error, ")
            var = f"{str(err['loc'][0]).upper()}: " if err["loc"] else ""
            problems.append(var + msg)
        raise ConfigError("Invalid configuration:\n  " + "\n  ".join(problems)) from None
