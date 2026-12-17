"""Minimal OpenAI-compatible server for the CI notebook run: no network, no key, no real model.

    python tests/stub_llm_server.py --port 8765     # then OPENROUTER_BASE_URL=http://127.0.0.1:8765/v1

POST /v1/chat/completions returns a fixed SOAP note when the request carries a json_schema response_format, and a
fixed Subjective/Objective judge verdict otherwise. GET /v1/models lists one model. Test tooling only.
"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

SOAP = {
    "encounters": [
        {
            "patient_summary": "Stub patient, stub complaint",
            "subjective": [
                {"text": "Patient reports a stub complaint", "source_quote": "stub", "basis": "patient_reported"}
            ],
            "objective": [
                {"text": "Clinician observed a stub finding", "source_quote": "stub", "basis": "clinician_observed"}
            ],
            "assessment": [{"text": "Stub assessment", "source_quote": "stub"}],
            "plan": [{"text": "Stub plan", "source_quote": "stub"}],
        }
    ]
}
# The judge indexes Objective items from 1; unknown ids are ignored by the validator.
VERDICTS = {"verdicts": [{"id": n, "label": "clinician_observed", "reason": "stub"} for n in range(1, 51)]}


class Handler(BaseHTTPRequestHandler):
    def _send(self, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path.rstrip("/") == "/v1/models":
            self._send(
                {"object": "list", "data": [{"id": "stub-model", "object": "model", "created": 0, "owned_by": "stub"}]}
            )
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        if self.path.rstrip("/") != "/v1/chat/completions":
            self.send_error(404)
            return
        request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        is_note = (request.get("response_format") or {}).get("type") == "json_schema"
        content = json.dumps(SOAP if is_note else VERDICTS)
        self._send(
            {
                "id": "stub",
                "object": "chat.completion",
                "created": 0,
                "model": "stub-model",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        )

    def log_message(self, format: str, *args: Any) -> None:  # keep CI output quiet
        pass


def make_server(port: int = 0) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8765)
    make_server(ap.parse_args().port).serve_forever()
