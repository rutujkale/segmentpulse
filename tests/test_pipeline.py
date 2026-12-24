"""End to end on a small dataset, with a local HTTP server standing in for Slack."""

import copy
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pandas as pd
import pytest

from segmentpulse import pipeline
from segmentpulse.alerts.slack import send
from segmentpulse.simulate.generate import generate
from segmentpulse.storage.db import Database


@pytest.fixture
def slack():
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/hook", received
    server.shutdown()


@pytest.fixture
def db_path(tmp_path, data, cfg, monkeypatch):
    monkeypatch.setattr(pipeline, "load_config", lambda: cfg)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    path = tmp_path / "t.duckdb"
    with Database(path) as db:
        for name, df in data.items():
            db.replace(name, df)
    return path


def test_range_then_single_week_equals_one_run(db_path, tmp_path):
    state = tmp_path / "s.pkl"
    pipeline.run(last=30, db_path=db_path, state_path=state, verbose=False)
    pipeline.run(31, 31, db_path=db_path, state_path=state, verbose=False)
    with Database(db_path) as db:
        split = db.read("assignments")
        drift = db.read("drift_log")
    pipeline.run(last=31, db_path=db_path, state_path=state, verbose=False)
    with Database(db_path) as db:
        pd.testing.assert_frame_equal(split, db.read("assignments"))
        pd.testing.assert_frame_equal(drift, db.read("drift_log"))
    with pytest.raises(SystemExit):
        pipeline.run(31, 31, db_path=db_path, state_path=state, verbose=False)


def test_planted_courier_failure_sends_one_slack_alert(db_path, tmp_path, slack, cfg):
    """Planted in weeks 71 to 75 for all customers. Weeks are run one by one, as in real use.

    This needs more customers than the other tests: with 1,500, a segment gets fewer than
    100 reviews in two weeks and the rating check is skipped on purpose.
    """
    cfg = copy.deepcopy(cfg)
    cfg["data"]["customers"] = 8000
    with Database(db_path) as db:
        for name, df in generate(cfg, seed=7, events="demo").items():
            db.replace(name, df)
    url, received = slack
    state = tmp_path / "s.pkl"
    pipeline.run(last=70, db_path=db_path, state_path=state, verbose=False)
    for w in range(71, 76):
        pipeline.run(w, w, db_path=db_path, state_path=state, webhook=url, verbose=False)
    ratings = [m["text"] for m in received if "Average rating" in m["text"]]
    assert len(ratings) == 1
    assert "UNEXPECTED SHIFT" in ratings[0] and "delivery" in ratings[0]


def test_slack_failures_do_not_raise_or_leak_the_url():
    assert send("x", None) == "not_configured"
    status = send("x", "http://127.0.0.1:9/secret-token", timeout=2)
    assert status.startswith("failed") and "secret" not in status
