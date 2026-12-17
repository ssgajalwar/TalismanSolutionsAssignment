# 0001. Transcribe audio locally

Status: accepted

## Context
Dictations are patient data. Sending audio to a hosted speech-to-text API would put raw voice recordings (which can
identify the speaker and the patient) in a third party's hands. The assignment also prefers local models.

## Decision
Speech-to-text runs on the machine that runs MedScribe, with open Whisper weights (`large-v3` by default, set with
`WHISPER_MODEL`). Audio is decoded with ffmpeg and transcribed in process (`transcribe.py`). The only data that
leaves the machine is the transcript text, sent to the configured LLM endpoint (see ADR 0003).
Decoding is set for faithful output: `temperature=0`, `condition_on_previous_text=False`, `language="en"`, and a
medical-vocabulary `initial_prompt` (`vocab.py`). The transcript is never rewritten by an LLM.

## Consequences
- Audio never crosses the trust boundary; uploaded files are written to a temporary directory and removed after
  the request or job.
- The first run downloads the weights (about 3 GB for large-v3); after that ASR works offline. The Docker image
  bakes them in.
- Measured on the sample (8 GB laptop): `large-v3-turbo` took 191 s, `large-v3` about 35 min, with 95.6% word agreement.
- Throughput is bounded by local hardware. `large-v3` on CPU is slow; see the scaling section of the README.
- English only, single speaker (no diarization).
- Accuracy on rare drug names is limited by Whisper. Numbers for this are not yet measured: `make eval-asr` produces
  them once a hand-corrected reference exists.
