"""Deterministic tests for publishing local replay files without requiring MongoDB."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "publish_replays_mongodb.py"
SPEC = importlib.util.spec_from_file_location("publish_replays_mongodb", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
publisher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(publisher)


def create_replay(tmp_path: Path, name: str = "run1") -> Path:
    run = tmp_path / name
    (run / "replay").mkdir(parents=True)
    (run / "replay/events.jsonl").write_text(
        "".join(json.dumps({"run_id": name, "sequence": i, "event_type": "training_step"}) + "\n" for i in [1, 2, 3]),
        encoding="utf-8",
    )
    (run / "run_manifest.json").write_text('{"status":"interrupted","profile":"laptop"}', encoding="utf-8")
    return run


def test_export_bundle_distinguishes_collaborators_and_preserves_events(tmp_path: Path) -> None:
    run = create_replay(tmp_path)
    first = publisher.bundle_for_run(run, "researcher-a")
    other = publisher.bundle_for_run(run, "researcher-b")
    assert first["runId"] != other["runId"]
    assert first["events"][-1]["sequence"] == 3
    assert first["runManifest"]["status"] == "interrupted"
    assert len(first["sha256"]) == 64


def test_rejects_invalid_sequences_and_run_names(tmp_path: Path) -> None:
    run = create_replay(tmp_path)
    (run / "replay/events.jsonl").write_text('{"run_id":"run1","sequence":2}\n{"run_id":"run1","sequence":2}\n')
    with pytest.raises(ValueError, match="Non-increasing"):
        publisher.bundle_for_run(run, "researcher-a")
    with pytest.raises(ValueError, match="Owner"):
        publisher.bundle_for_run(run, "Researcher A")


def test_rejects_mismatched_replay_manifest_checksum(tmp_path: Path) -> None:
    run = create_replay(tmp_path)
    (run / "replay/replay_manifest.json").write_text('{"sha256":"wrong"}')
    with pytest.raises(ValueError, match="SHA-256"):
        publisher.bundle_for_run(run, "researcher-a")

class FakeCursor:
    def __init__(self, values):
        self.values = values

    def sort(self, field, direction):
        assert field == "chunkIndex" and direction == 1
        self.values.sort(key=lambda row: row["chunkIndex"])
        return self

    def __iter__(self):
        return iter(self.values)


class FakeCollection:
    def __init__(self):
        self.docs = {}

    def find_one(self, filter_value, projection=None):
        return self.docs.get(filter_value["_id"])

    def update_one(self, filter_value, update, upsert=False):
        identifier = filter_value["_id"]
        if identifier not in self.docs and not upsert:
            return
        doc = self.docs.setdefault(identifier, {"_id": identifier})
        if "publishState" in filter_value and doc.get("publishState") != filter_value["publishState"]:
            return
        doc.update(update["$set"])

    def replace_one(self, filter_value, document, upsert=False):
        self.docs[filter_value["_id"]] = document

    def find(self, filter_value, projection=None):
        return FakeCursor([
            {key: value for key, value in doc.items() if key != "_id"}
            for doc in self.docs.values() if doc.get("runId") == filter_value["runId"]
        ])


def test_publish_is_idempotent_and_keeps_runs_hidden_until_complete(tmp_path: Path) -> None:
    bundle = publisher.bundle_for_run(create_replay(tmp_path), "researcher-a")
    db = {"runs": FakeCollection(), "replay_chunks": FakeCollection()}
    assert publisher.publish_bundle(db, bundle) == "published"
    assert db["runs"].docs[bundle["runId"]]["publishState"] == "ready"
    assert len(db["replay_chunks"].docs) == 1
    assert publisher.publish_bundle(db, bundle) == "unchanged"
    changed = {**bundle, "sha256": "different"}
    with pytest.raises(ValueError, match="already published"):
        publisher.publish_bundle(db, changed)


def test_publish_chunks_big_replay_and_preserves_order(tmp_path: Path) -> None:
    run = create_replay(tmp_path)
    (run / "replay/events.jsonl").write_text("".join(
        json.dumps({"run_id": run.name, "sequence": i}) + "\n" for i in range(1, 233)
    ))
    bundle = publisher.bundle_for_run(run, "researcher-b")
    db = {"runs": FakeCollection(), "replay_chunks": FakeCollection()}
    assert publisher.publish_bundle(db, bundle) == "published"
    assert len(db["replay_chunks"].docs) == 3
    ordered = sorted(db["replay_chunks"].docs.values(), key=lambda x: x["chunkIndex"])
    assert [item["firstSequence"] for item in ordered] == [1, 101, 201]
    assert [item["lastSequence"] for item in ordered] == [100, 200, 232]
