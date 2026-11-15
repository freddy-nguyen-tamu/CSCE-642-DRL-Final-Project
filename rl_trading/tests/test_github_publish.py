"""New Cloudflare publisher must not require local MongoDB credentials."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from urllib.error import HTTPError

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
publisher = importlib.import_module("publish_replays_github")


def test_worker_request_sends_github_token_only_to_upload_start(monkeypatch):
    requests = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def read(self):
            return b'{"status":"uploading","runId":"user__run1","uploadToken":"token"}'

    def fake_open(req, timeout):
        requests.append(req)
        return Response()

    monkeypatch.setattr(publisher, "urlopen", fake_open)
    publisher.worker_request("https://example.workers.dev", "/api/publish/start", {"test": 1}, github="SECRET")
    publisher.worker_request("https://example.workers.dev", "/api/publish/chunk", {"test": 1}, upload_token="session", method="PUT")
    assert requests[0].get_header("Authorization") == "Bearer SECRET"
    assert requests[1].get_header("Authorization") is None
    assert requests[1].get_header("X-upload-token") == "session"


def test_worker_request_rejects_excessive_bytes(monkeypatch):
    with pytest.raises(ValueError, match="exceeds"):
        publisher.worker_request("https://example.workers.dev", "/api/publish/start", {"tooLarge": "a" * (1024 * 1024)})


def test_cli_reports_missing_github_login_without_leaking_token(monkeypatch):
    def fake_run(*args, **kwargs):
        raise FileNotFoundError("gh")
    monkeypatch.setattr(publisher.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="gh auth login"):
        publisher.github_token()


def test_publish_run_uses_verified_owner_from_worker(tmp_path, monkeypatch):
    run = tmp_path / "sample-run"
    (run / "replay").mkdir(parents=True)
    (run / "replay/events.jsonl").write_text("".join(
        json.dumps({"run_id": "sample-run", "sequence": index, "event_type": "training_step"}) + "\n"
        for index in range(1, 4)
    ))
    requests = []

    def fake_request(url, endpoint, data, **kw):
        requests.append((endpoint, data, kw))
        if endpoint.endswith("start"):
            return {"status": "uploading", "runId": "github-user__sample-run", "uploadToken": "private-session"}
        if endpoint.endswith("finish"):
            return {"status": "published"}
        return {"status": "stored"}

    monkeypatch.setattr(publisher, "worker_request", fake_request)
    assert publisher.publish_run(run, "https://example.workers.dev", "github-token") == "github-user__sample-run"
    assert requests[0][2]["github"] == "github-token"
    assert requests[1][2]["upload_token"] == "private-session"
    assert requests[1][1]["events"][0]["sequence"] == 1
