"""The language model call, against a local server that speaks the chat completions format."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from segmentpulse.summarize.client import Summariser, llm_call
from segmentpulse.summarize.prompt import build_input, template

PROFILE = {
    "customers": 1200, "order_count": 2.5, "avg_order_value": 900, "discount_pct": 12.0,
    "cod_share": 0.42, "return_rate": 0.1, "avg_rating": 4.1, "tier1_share": 0.6,
}  # fmt: skip
DATA = build_input("SEG-001", "Metro regulars", 60, PROFILE, [], "stable", ([], []), {})


@pytest.fixture
def server(monkeypatch):
    replies, seen = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, self.headers["Authorization"], body))
            status, content = replies.pop(0)
            choice = {"finish_reason": "stop", "message": {"content": content}}
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [choice]}).encode())

        def log_message(self, *args):
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_BASE_URL", f"http://127.0.0.1:{http.server_port}/v1")
    yield replies, seen
    http.shutdown()


def _summarise(tmp_path):
    return Summariser("some-model", tmp_path, llm_call("some-model", "unused"))(DATA)


def test_no_key_means_no_model(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    assert llm_call("some-model", "http://unused") is None


def test_good_answer_is_used_and_cached(server, tmp_path):
    replies, seen = server
    replies.append((200, json.dumps(template(DATA))))
    assert _summarise(tmp_path)["source"] == "llm"
    assert _summarise(tmp_path)["source"] == "llm_cached"
    path, auth, body = seen[0]
    assert len(seen) == 1 and path == "/v1/chat/completions" and auth == "Bearer test-key"
    assert body["model"] == "some-model" and body["messages"][0]["role"] == "system"


def test_invented_number_is_rejected_then_retried(server, tmp_path):
    replies, seen = server
    bad = {**template(DATA), "summary": "This segment has 98,765 customers."}
    replies += [(200, json.dumps(bad)), (200, json.dumps(template(DATA)))]
    out = _summarise(tmp_path)
    assert out["source"] == "llm" and out["problems"]
    assert "rejected" in seen[1][2]["messages"][-1]["content"]


def test_provider_failure_falls_back_to_the_template(server, tmp_path):
    replies, _ = server
    replies += [(500, ""), (429, "")]
    out = _summarise(tmp_path)
    assert out["source"] == "template_after_failure"
    assert "test-key" not in " ".join(out["problems"])
