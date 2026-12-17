"""Part A: local speech-to-text.

Two interchangeable backends behind one `Transcriber` interface:

* **mlx-whisper**: runs Whisper on the Apple Silicon GPU via Apple's MLX. This is the fastest local option on a Mac.
* **faster-whisper**: CTranslate2 implementation for CPU / NVIDIA CUDA, with built-in Silero VAD.
  This is the portable option for Linux or GPU servers.

Both run fully offline once the weights are cached, so no audio leaves the machine.

Decoding settings chosen for *verbatim, faithful* medical transcription:
* `temperature=0`: deterministic greedy/beam decoding with no creative sampling.
* `condition_on_previous_text=False`: stops one mis-decoded window from propagating
  and stops the repetition loops Whisper is known for on long recordings.
* `initial_prompt`: medical-vocabulary priming (see `vocab.py`).
* `language="en"`: skips language detection.
"""

from __future__ import annotations

import json
import logging
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .audio import load_audio
from .errors import ASRError
from .provenance import library_version, sha256_file
from .vocab import MEDICAL_PROMPT

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt
    from faster_whisper import WhisperModel

log = logging.getLogger(__name__)

# Short names -> concrete model repos per backend.
_MLX_MODELS = {
    "tiny": "mlx-community/whisper-tiny-mlx",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
    "medium": "mlx-community/whisper-medium-mlx",
    "small": "mlx-community/whisper-small-mlx",
}
_FW_MODELS = {
    "tiny": "tiny",
    "large-v3": "large-v3",
    "large-v3-turbo": "large-v3-turbo",
    "medium": "medium",
    "small": "small",
}


@dataclass
class Segment:
    start: float
    end: float
    text: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None


@dataclass
class Transcript:
    text: str
    segments: list[Segment]
    backend: str
    model: str
    audio_duration_s: float
    elapsed_s: float
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def real_time_factor(self) -> float:
        """Processing time divided by audio duration (lower is faster; <1 means faster than real time)."""
        return round(self.elapsed_s / self.audio_duration_s, 3) if self.audio_duration_s else 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["real_time_factor"] = self.real_time_factor
        return d

    def asr_provenance(self) -> dict[str, Any]:
        """ASR fields for `transcript_to_soap(transcript_meta=...)`."""
        return {
            "asr_backend": self.backend,
            "asr_model": self.model,
            "asr_library_version": self.meta.get("asr_library_version"),
            "audio_sha256": self.meta.get("audio_sha256"),
            "asr_backend_fallback": self.meta.get("backend_fallback"),
        }

    @classmethod
    def load(cls, segments_json: str | Path) -> Transcript:
        """Reload a transcript previously written by `save()` (avoids re-running ASR)."""
        d = json.loads(Path(segments_json).read_text(encoding="utf-8"))
        d.pop("real_time_factor", None)
        d["segments"] = [Segment(**s) for s in d["segments"]]
        return cls(**d)

    def save(self, out_dir: str | Path, stem: str = "transcript") -> dict[str, Path]:
        """Write `<stem>_raw.txt` (verbatim text) and `<stem>_segments.json` (timestamps + metadata)."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        txt = out_dir / f"{stem}_raw.txt"
        js = out_dir / f"{stem}_segments.json"
        txt.write_text(self.text.strip() + "\n", encoding="utf-8")
        js.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return {"text": txt, "segments": js}


def _is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def _mlx_available() -> tuple[bool, str]:
    """(available, reason-if-not). Small and injectable so tests need not import mlx."""
    if not _is_apple_silicon():
        return False, "not Apple Silicon"
    try:
        import mlx_whisper  # noqa: F401
    except ImportError:
        return False, "mlx_whisper is not importable"
    return True, ""


def resolve_backend(backend: str = "auto", allow_fallback: bool = True) -> tuple[str, dict[str, str] | None]:
    """Return (backend to use, fallback record or None). A fallback is logged and recorded, never silent."""
    if backend not in ("auto", "mlx"):
        return backend, None
    ok, reason = _mlx_available()
    if ok:
        return "mlx", None
    if backend == "mlx" and not allow_fallback:
        raise ASRError(
            f"ASR backend 'mlx' is unavailable ({reason}) and fallback is disabled; "
            f"install mlx-whisper on Apple Silicon or set ASR_ALLOW_FALLBACK=true."
        )
    log.warning("ASR backend %r unavailable (%s); falling back to faster-whisper", backend, reason)
    return "faster-whisper", {"requested": backend, "used": "faster-whisper", "reason": reason}


class Transcriber:
    """Load once, transcribe many. Model weights are cached after first load."""

    def __init__(
        self,
        model: str = "large-v3",
        backend: str = "auto",
        initial_prompt: str | None = MEDICAL_PROMPT,
        language: str = "en",
        allow_fallback: bool = True,
    ) -> None:
        self.backend, self.backend_fallback = resolve_backend(backend, allow_fallback)
        self.model_name = model
        self.initial_prompt = initial_prompt
        self.language = language
        self._fw_model: WhisperModel | None = None  # lazily created faster-whisper model

    # ------------------------------------------------------------------ public
    def transcribe(self, audio_path: str | Path, max_seconds: float | None = None) -> Transcript:
        """`max_seconds` caps the decoded audio (InputError 413 "audio_too_long" past it); None means no cap."""
        audio_sha256 = sha256_file(audio_path)
        audio = load_audio(audio_path, max_seconds=max_seconds)
        duration = len(audio) / 16_000
        t0 = time.perf_counter()
        if self.backend == "mlx":
            text, segments, meta = self._run_mlx(audio)
        elif self.backend == "faster-whisper":
            text, segments, meta = self._run_faster_whisper(audio)
        else:
            raise ValueError(f"Unknown ASR backend: {self.backend}")
        elapsed = time.perf_counter() - t0
        meta = {**meta, "audio_sha256": audio_sha256, "asr_library_version": library_version(self.backend)}
        if self.backend_fallback:
            meta["backend_fallback"] = self.backend_fallback
        return Transcript(
            text=text,
            segments=segments,
            backend=self.backend,
            model=self.model_name,
            audio_duration_s=round(duration, 2),
            elapsed_s=round(elapsed, 2),
            meta=meta,
        )

    def warm_up(self) -> None:
        """Load the model weights now by decoding one second of silence, so the first request does not pay for it."""
        import numpy as np

        silence = np.zeros(16_000, dtype=np.float32)
        (self._run_mlx if self.backend == "mlx" else self._run_faster_whisper)(silence)

    # ----------------------------------------------------------------- backends
    def _run_mlx(self, audio: npt.NDArray[np.float32]) -> tuple[str, list[Segment], dict[str, Any]]:  # pragma: no cover
        import mlx_whisper

        repo = _MLX_MODELS.get(self.model_name, self.model_name)
        result = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=repo,
            language=self.language,
            temperature=0.0,
            condition_on_previous_text=False,
            initial_prompt=self.initial_prompt,
            word_timestamps=True,
            # Skip silent gaps longer than 2 s that would otherwise invite hallucinated text.
            hallucination_silence_threshold=2.0,
            verbose=None,
        )
        segments = [
            Segment(
                start=round(s["start"], 2),
                end=round(s["end"], 2),
                text=s["text"].strip(),
                avg_logprob=s.get("avg_logprob"),
                no_speech_prob=s.get("no_speech_prob"),
            )
            for s in result["segments"]
        ]
        text = " ".join(s.text for s in segments if s.text)
        return text, segments, {"repo": repo}

    def _run_faster_whisper(
        self, audio: npt.NDArray[np.float32]
    ) -> tuple[str, list[Segment], dict[str, Any]]:  # pragma: no cover
        from faster_whisper import WhisperModel

        if self._fw_model is None:
            # int8 on CPU keeps memory low with negligible accuracy loss; CUDA gets float16.
            try:
                import ctranslate2

                cuda = ctranslate2.get_cuda_device_count() > 0
            except Exception:
                cuda = False
            self._fw_model = WhisperModel(
                _FW_MODELS.get(self.model_name, self.model_name),
                device="cuda" if cuda else "cpu",
                compute_type="float16" if cuda else "int8",
            )
        seg_iter, info = self._fw_model.transcribe(
            audio,
            language=self.language,
            beam_size=5,
            temperature=0.0,
            condition_on_previous_text=False,
            initial_prompt=self.initial_prompt,
            vad_filter=True,  # Silero VAD: drop non-speech before decoding
            vad_parameters={"min_silence_duration_ms": 500},
        )
        segments = [
            Segment(
                start=round(s.start, 2),
                end=round(s.end, 2),
                text=s.text.strip(),
                avg_logprob=s.avg_logprob,
                no_speech_prob=s.no_speech_prob,
            )
            for s in seg_iter
        ]
        text = " ".join(s.text for s in segments if s.text)
        return text, segments, {"language_probability": info.language_probability}


def find_repetitions(transcript: Transcript, min_repeats: int = 3) -> list[str]:
    """Flag a classic Whisper failure: the same segment text emitted several times in a row."""
    flagged, run, prev = [], 1, None
    for seg in transcript.segments:
        if seg.text and seg.text == prev:
            run += 1
            if run == min_repeats:
                flagged.append(seg.text)
        else:
            run = 1
        prev = seg.text
    return flagged
