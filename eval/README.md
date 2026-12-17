# Evaluation harness

Run from the project root. Tests for the scoring code: `.venv/bin/python -m pytest tests/test_eval.py`.

## E1/E2: ASR (WER, CER, medical-term recall)

    python -m eval.asr_eval

Transcribes the sample audio with large-v3 and large-v3-turbo, each with and without the vocabulary prompt, and prints
WER/CER (jiwer, after lowercasing and punctuation/hyphen/decimal normalization) and medical-term recall. Hypotheses
are cached in `outputs/eval/asr/<model>-<prompt|noprompt>.txt`; delete a file to retranscribe. This loads Whisper.

### Creating the reference (required, by hand)

1. Run the pipeline once so `outputs/transcript_raw.txt` exists.
2. Copy it to `eval/reference_transcript.txt`.
3. Listen to `data/sample_dictation.mp3` and correct every error (words, drug names, numbers). Do not leave
   machine output uncorrected: errors in the reference bias every score.

Without this file the command prints how to create it and exits with status 2.

### Medical terms

List the clinically important terms (drugs with doses, anatomy, findings) from the corrected reference in
`eval/medical_terms.txt`, one per line (`#` for comments). Recall is the share found as a whole phrase,
case-insensitive, in each hypothesis. The shipped file has no terms, so recall prints "n/a" until you add them.

## E3: SOAP placement

    python -m eval.soap_eval [--models ...] [--limit N] [--no-judge]

Runs `eval/soap_cases.jsonl` (17 synthetic cases, invented patients: dictations plus two doctor-patient conversations without speaker labels, D9/D10) through each model. **Paid OpenRouter
calls**: about 2 per case per model with the judge. Prints placement accuracy and S->O leak before/after the
validator, grounding failure rate, median latency and the S3 injection case; writes `outputs/eval/soap/<model>.json`.
Start with `--limit 2`. Default models are in `DEFAULT_MODELS` in `eval/soap_eval.py` (check the ids on OpenRouter).

Each case: `{"id", "note", "dictation", "facts": [{"quote", "section": "S|O|A|P"}]}`; the quote must be an exact
substring of the dictation (checked by a test). The injection case also has `injection_canary`: it fails if that
string shows up in any generated statement.

## E4: model comparison

    python -m eval.compare_models

Aggregates `outputs/eval/soap/*.json` into `docs/model-selection.md`. Writes nothing if there are no results.
