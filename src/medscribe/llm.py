"""Thin OpenRouter client (OpenAI-compatible API) with JSON handling and privacy routing."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, cast
from urllib.parse import urlparse

from openai import APIConnectionError, APIStatusError, BadRequestError, NotFoundError, OpenAI
from openai.types.chat import ChatCompletionMessageParam
from openai.types.shared_params import ResponseFormatJSONObject, ResponseFormatJSONSchema

from .config import Settings
from .errors import LLMError, TruncatedOutputError
from .logging_setup import current_request_id

__all__ = ["LLMClient", "LLMError", "TruncatedOutputError"]

MAX_TOKENS_CAP = 16384

log = logging.getLogger(__name__)


def _extract_json(text: str) -> dict[str, Any]:
    """Parse JSON even if the model wrapped it in ```json fences or added stray prose."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    try:
        return cast("dict[str, Any]", json.loads(text))
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return cast("dict[str, Any]", json.loads(text[start : end + 1]))
        raise


def _fields(
    request_id: str | None,
    model: str,
    attempt: int,
    error_type: str | None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
) -> dict[str, Any]:
    """Structured log fields (see logging_setup.EXTRA_FIELDS): ids, model, counts and error type only."""
    fields: dict[str, Any] = {
        "request_id": request_id,
        "model": model,
        "attempt": attempt,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }
    if error_type:
        fields["error_type"] = error_type
    return fields


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        if not settings.openrouter_api_key:
            raise LLMError("OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key.")
        self.settings = settings
        self.client = OpenAI(
            base_url=settings.openrouter_base_url,
            api_key=settings.openrouter_api_key,
            timeout=settings.llm_timeout_s,
            max_retries=settings.llm_max_retries,  # SDK retries 429/5xx with backoff
            default_headers={"X-Title": "medscribe-soap"},
        )
        # Privacy: only route to providers that do not store or train on prompts.
        provider: dict[str, Any] = {"data_collection": "deny"}
        if settings.openrouter_zdr:
            provider["zdr"] = True
        self.provider_prefs = provider
        # `provider` is an OpenRouter routing field; other OpenAI-compatible servers (vLLM) may reject unknown fields.
        host = urlparse(settings.openrouter_base_url).hostname or ""
        self.is_openrouter = host == "openrouter.ai" or host.endswith(".openrouter.ai")

    def chat_json(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        json_schema: dict[str, Any] | None = None,
        schema_name: str = "output",
        max_tokens: int = 4096,
        request_id: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Run a chat completion that must return a JSON object.

        Tries strict JSON-schema structured output first (only providers that support it);
        falls back to plain JSON mode only if the provider rejects it with HTTP 400 (or 404: no provider supports it).
        OpenRouter provider preferences are sent only when the base URL is OpenRouter.
        If the output is cut off (finish_reason == "length") it retries once with doubled
        max_tokens, then raises TruncatedOutputError.
        Never logs or raises message text derived from prompts or completions (PHI).
        `request_id` defaults to the current request's id (set by the API middleware).
        Returns (parsed_json, usage_info).
        """
        model = model or self.settings.llm_model
        request_id = request_id or current_request_id()
        attempts: list[tuple[ResponseFormatJSONSchema | ResponseFormatJSONObject, dict[str, Any]]] = []
        if json_schema is not None:
            attempts.append(
                (
                    {
                        "type": "json_schema",
                        "json_schema": {"name": schema_name, "strict": True, "schema": json_schema},
                    },
                    {**self.provider_prefs, "require_parameters": True},
                )
            )
        attempts.append(({"type": "json_object"}, self.provider_prefs))

        last_err = "no attempt made"
        for n, (response_format, provider) in enumerate(attempts, start=1):
            is_schema_attempt = response_format["type"] == "json_schema"
            extra_body = {"provider": provider} if self.is_openrouter else None  # None: no extra body at all
            tokens = max_tokens
            for grow in (True, False):
                try:
                    resp = self.client.chat.completions.create(
                        model=model,
                        # Our messages are plain {"role", "content"} str dicts, which is what the SDK TypedDicts hold.
                        messages=cast("list[ChatCompletionMessageParam]", messages),
                        temperature=0,
                        max_tokens=tokens,
                        response_format=response_format,
                        extra_body=extra_body,
                    )
                except (BadRequestError, NotFoundError) as e:
                    # 400: the request shape was rejected. 404 on the json_schema attempt only: OpenRouter answers
                    # "No endpoints found that can handle the requested parameters" when `require_parameters` (strict
                    # schema support) cannot be met. Either way, try the next response_format. A 404 on the last
                    # (json_object) attempt is a real error (e.g. an unknown model) and is raised below.
                    if isinstance(e, NotFoundError) and not is_schema_attempt:
                        log.warning(
                            "LLM call failed model=%s attempt=%d request_id=%s status=%s",
                            model,
                            n,
                            request_id,
                            e.status_code,
                            extra=_fields(request_id, model, n, type(e).__name__),
                        )
                        raise LLMError(
                            f"LLM request failed with HTTP {e.status_code}", status_code=e.status_code
                        ) from None
                    log.warning(
                        "LLM call rejected (HTTP %s) model=%s attempt=%d request_id=%s",
                        e.status_code,
                        model,
                        n,
                        request_id,
                        extra=_fields(request_id, model, n, type(e).__name__),
                    )
                    last_err = f"HTTP {e.status_code}"
                    break  # fall back to the next response_format
                except APIStatusError as e:
                    log.warning(
                        "LLM call failed model=%s attempt=%d request_id=%s status=%s",
                        model,
                        n,
                        request_id,
                        e.status_code,
                        extra=_fields(request_id, model, n, type(e).__name__),
                    )
                    raise LLMError(f"LLM request failed with HTTP {e.status_code}", status_code=e.status_code) from None
                except APIConnectionError as e:  # includes APITimeoutError
                    log.warning(
                        "LLM call failed model=%s attempt=%d request_id=%s error=%s",
                        model,
                        n,
                        request_id,
                        type(e).__name__,
                        extra=_fields(request_id, model, n, type(e).__name__),
                    )
                    raise LLMError(f"LLM request failed: {type(e).__name__}") from None
                choice = resp.choices[0]
                content = choice.message.content or ""
                prompt_tokens = getattr(resp.usage, "prompt_tokens", None)
                completion_tokens = getattr(resp.usage, "completion_tokens", None)
                if choice.finish_reason == "length":
                    log.warning(
                        "LLM output truncated model=%s attempt=%d request_id=%s max_tokens=%d "
                        "prompt_tokens=%s completion_tokens=%s",
                        model,
                        n,
                        request_id,
                        tokens,
                        prompt_tokens,
                        completion_tokens,
                        extra=_fields(request_id, model, n, None, prompt_tokens, completion_tokens),
                    )
                    if grow and tokens < MAX_TOKENS_CAP:
                        tokens = min(tokens * 2, MAX_TOKENS_CAP)
                        continue
                    raise TruncatedOutputError(f"LLM output was truncated at max_tokens={tokens}")
                usage = {
                    "model": resp.model,
                    "response_format": response_format["type"],
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                }
                try:
                    return _extract_json(content), usage
                except json.JSONDecodeError as e:
                    log.warning(
                        "LLM returned non-JSON output error=%s model=%s attempt=%d request_id=%s "
                        "prompt_tokens=%s completion_tokens=%s",
                        type(e).__name__,
                        model,
                        n,
                        request_id,
                        prompt_tokens,
                        completion_tokens,
                        extra=_fields(request_id, model, n, type(e).__name__, prompt_tokens, completion_tokens),
                    )
                    last_err = "non-JSON output"
                    break
        raise LLMError(f"All LLM attempts failed: {last_err}")
