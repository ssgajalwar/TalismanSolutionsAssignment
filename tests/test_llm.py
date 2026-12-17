"""LLM client defects: PHI in logs/errors (D1), truncated output (D2), fallback on wrong errors (D3)."""

import logging
from types import SimpleNamespace

import httpx
import openai
import pytest
from pydantic import ValidationError

from medscribe.config import Settings
from medscribe.errors import ASRError, InputError, LLMError, MedScribeError, SchemaError, TruncatedOutputError
from medscribe.llm import LLMClient
from medscribe.logging_setup import JsonFormatter
from medscribe.schema import SOAPDocument
from medscribe.soap import generate_soap_document

PHRASE = "zebra-pelvis-xyzzy"
SCHEMA = {"type": "object"}


def _resp(content, finish_reason="stop"):
    return SimpleNamespace(
        model="m",
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=2),
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)],
    )


def _status_error(status):
    r = httpx.Response(status, request=httpx.Request("POST", "https://x"))
    cls = openai.NotFoundError if status == 404 else openai.APIStatusError  # the SDK raises NotFoundError for 404
    return cls("boom", response=r, body=None)


class FakeCompletions:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def create(self, **kw):
        self.calls.append(kw)
        o = self.outcomes.pop(0)
        if isinstance(o, Exception):
            raise o
        return o


def make_client(*outcomes, **settings):
    llm = LLMClient(Settings(_env_file=None, openrouter_api_key="dummy", **settings))
    comps = FakeCompletions(*outcomes)
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=comps))
    return llm, comps


def test_error_hierarchy():
    for cls in (ASRError, LLMError, SchemaError, InputError):
        assert issubclass(cls, MedScribeError)
    assert issubclass(TruncatedOutputError, LLMError)


def test_d1_no_phi_in_logs_or_exceptions(caplog):
    caplog.set_level(logging.DEBUG)
    msgs = [{"role": "user", "content": PHRASE}]
    # (a) non-JSON completion echoing the phrase
    llm, _ = make_client(_resp(f"not json {PHRASE}"), _resp(f"not json {PHRASE}"))
    with pytest.raises(LLMError) as e1:
        llm.chat_json(msgs, json_schema=SCHEMA, request_id="req-1")
    assert PHRASE not in str(e1.value)
    # (b) schema-invalid completion echoing the phrase
    bad = f'{{"encounters": "{PHRASE}"}}'
    # precondition: pydantic really echoes the phrase, so the assertions below test our redaction, not luck
    with pytest.raises(ValidationError) as raw:
        SOAPDocument.model_validate_json(bad)
    assert PHRASE in str(raw.value)
    llm, _ = make_client(_resp(bad), _resp(bad))
    with pytest.raises(SchemaError) as e2:
        generate_soap_document(PHRASE, llm, request_id="req-2")
    assert PHRASE not in str(e2.value)
    assert PHRASE not in caplog.text
    assert all(PHRASE not in r.getMessage() for r in caplog.records)
    assert all(PHRASE not in JsonFormatter().format(r) for r in caplog.records)  # what production writes
    assert "req-1" in caplog.text


def test_d2_length_retries_once_with_doubled_max_tokens():
    llm, comps = make_client(_resp('{"a":', "length"), _resp('{"a": 1}'))
    data, _ = llm.chat_json([], max_tokens=1000)
    assert data == {"a": 1}
    assert [c["max_tokens"] for c in comps.calls] == [1000, 2000]


def test_d2_length_twice_raises_truncated():
    llm, comps = make_client(_resp('{"a": 1}', "length"), _resp('{"a": 1}', "length"))
    with pytest.raises(TruncatedOutputError):
        llm.chat_json([], max_tokens=1000)
    assert len(comps.calls) == 2


def test_d2_max_tokens_capped():
    llm, comps = make_client(_resp("{", "length"), _resp("{", "length"))
    with pytest.raises(TruncatedOutputError):
        llm.chat_json([], max_tokens=12000)
    assert comps.calls[1]["max_tokens"] == 16384


@pytest.mark.parametrize(
    "status,falls_back",
    [(400, True), (401, False), (402, False), (403, False), (404, True), (429, False), (500, False), (503, False)],
)
def test_d3_fallback_only_on_400_or_404(status, falls_back):
    err = (
        openai.BadRequestError(
            "bad", response=httpx.Response(400, request=httpx.Request("POST", "https://x")), body=None
        )
        if status == 400
        else _status_error(status)
    )
    llm, comps = make_client(err, _resp('{"a": 1}'))
    if falls_back:
        data, usage = llm.chat_json([], json_schema=SCHEMA)
        assert data == {"a": 1} and usage["response_format"] == "json_object"
        assert len(comps.calls) == 2
    else:
        with pytest.raises(LLMError) as e:
            llm.chat_json([], json_schema=SCHEMA)
        assert e.value.status_code == status
        assert len(comps.calls) == 1


def test_d3_connection_error_wrapped():
    req = httpx.Request("POST", "https://x")
    llm, comps = make_client(openai.APIConnectionError(request=req))
    with pytest.raises(LLMError):
        llm.chat_json([], json_schema=SCHEMA)
    assert len(comps.calls) == 1


def test_i4_404_on_the_json_object_attempt_raises():
    """404 falls back only from the json_schema attempt; on the last (json_object) attempt it is an error."""
    llm, comps = make_client(_status_error(404), _status_error(404))
    with pytest.raises(LLMError) as e:
        llm.chat_json([], json_schema=SCHEMA)
    assert e.value.status_code == 404 and len(comps.calls) == 2
    assert comps.calls[1]["response_format"] == {"type": "json_object"}
    llm, comps = make_client(_status_error(404))
    with pytest.raises(LLMError):
        llm.chat_json([])  # no schema: the json_object attempt is the first and only one
    assert len(comps.calls) == 1


@pytest.mark.parametrize(
    "base_url,sends_provider",
    [
        ("https://openrouter.ai/api/v1", True),
        ("https://eu.openrouter.ai/api/v1", True),
        ("http://vllm-host:8000/v1", False),
        ("https://openrouter.ai.evil.example/v1", False),
    ],
)
def test_i3_provider_prefs_only_sent_to_openrouter(base_url, sends_provider):
    llm, comps = make_client(_resp('{"a": 1}'), openrouter_base_url=base_url)
    llm.chat_json([], json_schema=SCHEMA)
    call = comps.calls[0]
    if sends_provider:
        assert call["extra_body"]["provider"]["data_collection"] == "deny"
        assert call["extra_body"]["provider"]["require_parameters"] is True
    else:
        assert call["extra_body"] is None  # the SDK sends no extra body fields
