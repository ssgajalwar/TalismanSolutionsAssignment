# 0002. ASR backend: mlx-whisper on Apple Silicon, faster-whisper elsewhere

Status: accepted

## Context
The development machine is an Apple Silicon Mac, where faster-whisper (CTranslate2) only uses the CPU. Servers are
usually Linux, CPU or NVIDIA. One backend does not serve both well.

## Decision
`Transcriber` has two interchangeable backends behind one interface:
- **mlx-whisper**: Whisper on the Apple GPU through MLX. Optional dependency (`mlx` extra).
- **faster-whisper**: CPU (int8) or CUDA (float16, chosen automatically if CTranslate2 sees a GPU), with Silero VAD.
  Always installed; this is the Docker image's backend.

`ASR_BACKEND` is `auto` (default), `mlx` or `faster-whisper`. Fallback rules (`resolve_backend`):
- `faster-whisper` is used as asked.
- `auto` or `mlx` with mlx usable (Apple Silicon and `mlx_whisper` importable) selects mlx.
- Otherwise, with `ASR_ALLOW_FALLBACK=true` (default), faster-whisper is used, a warning is logged and the
  fallback `{requested, used, reason}` is stored in the note's provenance (`asr_backend_fallback`).
- With `ASR_ALLOW_FALLBACK=false` and `ASR_BACKEND=mlx`, startup fails with a clear error instead. (`auto` always
  falls back, since it only asks for the best available backend.)

## Consequences
- A silent change of backend is not possible: it is logged and recorded with the note.
- The two backends can produce slightly different transcripts for the same audio, so provenance records the
  backend, model and library version.
- The backend code paths that need the real models are excluded from unit-test coverage and are exercised by the
  `integration` test (faster-whisper `tiny`) only; the mlx path is not run in CI.
