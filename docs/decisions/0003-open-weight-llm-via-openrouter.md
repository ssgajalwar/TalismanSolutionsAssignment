# 0003. Open-weight LLM through OpenRouter

Status: accepted

## Context
Structuring a transcript into a SOAP note needs a capable LLM. A 70B-class model does not fit in the 8 GB RAM of the
development machine. Patient text must not be stored or used for training by the provider, and production should be
able to move the model inside the organization's network.

## Decision
- Use the OpenAI-compatible API of OpenRouter (`openai` SDK, `OPENROUTER_BASE_URL`), default model
  `meta-llama/llama-3.3-70b-instruct`.
- Only open-weight models are allowed while `OPEN_WEIGHTS_ONLY=true` (default). `config.py` checks `LLM_MODEL`
  and `JUDGE_MODEL` against an allowlist of model families (`OPEN_WEIGHT_PATTERNS`) and refuses to start otherwise.
  Proprietary tiers that share a vendor prefix are deliberately not matched. The allowlist is a pattern list kept by
  hand, so new open-weight families need an entry.
- Privacy routing on every request: `provider.data_collection = "deny"`; `OPENROUTER_ZDR=true` adds `zdr` to restrict
  routing to zero-data-retention endpoints.
- Structured output: strict `json_schema` first (with `require_parameters`), plain JSON mode if the endpoint answers
  HTTP 400, then Pydantic validation and one repair attempt (`soap.py`).
- Prompts, responses and exception text are never logged (`llm.py`, `logging_setup.py`).

## Consequences
- Because the model is open-weight, the same model can be served by vLLM inside the network by changing
  `OPENROUTER_BASE_URL` and `LLM_MODEL` (README, "Self-hosted LLM"). No code change is intended, but this path has
  not been run against a real vLLM server in this project.
- With the default setup the transcript text goes to OpenRouter and the provider it routes to. `data_collection: deny`
  and ZDR are routing preferences honoured by OpenRouter; they are not a contract with the provider. Real PHI
  needs a data-processing agreement or the self-hosted path.
- The judge (ADR 0004) is a second call to the same endpoint, so it crosses the same boundary.
- Model choice (E4) is not yet decided by data: `docs/model-selection.md` is filled in by `make eval-soap` followed by
  `python -m eval.compare_models`.
