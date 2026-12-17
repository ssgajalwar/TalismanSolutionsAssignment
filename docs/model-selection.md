# Model selection

## Speech-to-text (measured on `data/sample_dictation.mp3`, 13.75 min, 8 GB Apple Silicon laptop, mlx backend)

| Model | Time | Real-time factor | Words |
|---|---|---|---|
| `large-v3` | about 35 min (machine under memory pressure) | about 2.6 | 1471 |
| `large-v3-turbo` | 191 s | 0.23 | 1444 |

The transcripts agree on 95.6% of words; most differences are fillers ("um", "uh"). Word error rate against a
hand-corrected reference has **not** been measured (`make eval-asr` needs `eval/reference_transcript.txt`), so this
table shows speed and agreement, not accuracy. The committed outputs use `large-v3-turbo`.

## SOAP LLM (E4)

Results pending. No model comparison has been run yet; every output so far uses `meta-llama/llama-3.3-70b-instruct`.

To produce them (paid OpenRouter calls, 4 models x 15 cases):

    python -m eval.soap_eval
    python -m eval.compare_models

`compare_models` overwrites this whole file with a table built only from `outputs/eval/soap/*.json`, so the speech-to-text
numbers above are also recorded in `docs/decisions/0001-local-asr.md`.
