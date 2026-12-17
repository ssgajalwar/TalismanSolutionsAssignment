"""The stub LLM server used by the CI notebook run speaks enough OpenAI-compatible HTTP for the real client."""

import json
import threading

import pytest
from openai import OpenAI

from medscribe.schema import SOAPDocument, strict_json_schema
from tests import stub_llm_server


@pytest.fixture
def client():
    server = stub_llm_server.make_server(port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield OpenAI(base_url=f"http://127.0.0.1:{server.server_address[1]}/v1", api_key="dummy", max_retries=0)
    server.shutdown()
    server.server_close()


def test_models_endpoint_lists_a_model(client):
    assert len(client.models.list().data) >= 1


def test_json_schema_request_returns_a_valid_soap_document(client):
    resp = client.chat.completions.create(
        model="m",
        messages=[{"role": "user", "content": "x"}],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "o", "strict": True, "schema": strict_json_schema(SOAPDocument)},
        },
    )
    doc = SOAPDocument.model_validate_json(resp.choices[0].message.content)
    assert doc.encounters and doc.encounters[0].subjective
    assert resp.choices[0].finish_reason == "stop"


def test_request_without_schema_returns_a_judge_verdict(client):
    resp = client.chat.completions.create(
        model="m", messages=[{"role": "user", "content": "x"}], response_format={"type": "json_object"}
    )
    verdicts = json.loads(resp.choices[0].message.content)["verdicts"]
    assert verdicts and {"id", "label", "reason"} <= verdicts[0].keys()
