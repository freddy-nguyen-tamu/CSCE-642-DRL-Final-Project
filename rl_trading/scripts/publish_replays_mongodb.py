"""Publish recorded CSCEDRL replays to MongoDB Atlas, without changing training.

Usage (from repository root):
    python rl_trading/scripts/publish_replays_mongodb.py --owner researcher-a --all
    python rl_trading/scripts/publish_replays_mongodb.py --owner researcher-a --run-id my_run

The writer's CSCEDRL_MONGODB_URI stays in rl_trading/.env (never committed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT = Path(__file__).resolve()
PROJECT = SCRIPT.parents[1]
RESULTS = PROJECT / "results" / "experiments"
CHUNK_SIZE = 100
VALID_NAME = re.compile(r"[A-Za-z0-9._-]{1,100}\Z")
VALID_OWNER = re.compile(r"[a-z0-9-]{1,25}\Z")


def load_environment(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = line.strip()
        if not entry or entry.startswith("#") or "=" not in entry:
            continue
        key, value = entry.split("=", 1)
        key = key.strip()
        if key == "CSCEDRL_MONGODB_URI":
            os.environ.setdefault(key, value.strip().strip('"').strip("'"))


def read_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def read_replay(run_dir: Path) -> tuple[list[dict[str, Any]], str]:
    path = run_dir / "replay" / "events.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Missing replay events: {path}")
    digest = hashlib.sha256()
    events: list[dict[str, Any]] = []
    previous = 0
    with path.open("rb") as stream:
        for number, raw in enumerate(stream, 1):
            digest.update(raw)
            if not raw.strip():
                continue
            try:
                event = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on event line {number}: {path}") from exc
            if not isinstance(event, dict):
                raise ValueError(f"Expected JSON object at line {number}")
            sequence = event.get("sequence")
            if type(sequence) is not int or sequence <= previous:
                raise ValueError(f"Non-increasing or invalid event sequence at line {number}")
            if event.get("run_id") != run_dir.name:
                raise ValueError(f"Event has wrong run_id on line {number}")
            previous = sequence
            events.append(event)
    if not events:
        raise ValueError(f"Replay file has no events: {path}")
    return events, digest.hexdigest()


def bundle_for_run(run_dir: Path, owner: str) -> dict[str, Any]:
    if not VALID_OWNER.fullmatch(owner):
        raise ValueError("Owner must be 1-25 lowercase letters, digits, or hyphens")
    if not VALID_NAME.fullmatch(run_dir.name):
        raise ValueError("Run ID contains invalid characters")
    public_id = f"{owner}__{run_dir.name}"
    if len(public_id) > 120:
        raise ValueError("Combined owner and run name is too long")
    events, sha256 = read_replay(run_dir)
    manifest = read_optional_json(run_dir / "run_manifest.json")
    replay_manifest = read_optional_json(run_dir / "replay" / "replay_manifest.json")
    if replay_manifest and replay_manifest.get("sha256") and replay_manifest["sha256"] != sha256:
        raise ValueError(f"Replay SHA-256 differs from replay_manifest.json: {run_dir.name}")
    if replay_manifest and replay_manifest.get("event_count") is not None:
        if replay_manifest["event_count"] != len(events):
            raise ValueError(f"Replay event count differs from replay_manifest.json: {run_dir.name}")
    return {
        "runId": public_id,
        "sourceRunId": run_dir.name,
        "owner": owner,
        "events": events,
        "sha256": sha256,
        "runManifest": manifest,
        "selectionPlan": read_optional_json(run_dir / "selection_plan.json"),
        "finalSummary": read_optional_json(run_dir / "final" / "final_summary.json"),
        "verdict": read_optional_json(run_dir / "final" / "outperformance_verdict.json"),
        "replayManifest": replay_manifest,
    }


def publish_bundle(db: Any, bundle: dict[str, Any]) -> str:
    run_id = bundle["runId"]
    events = bundle["events"]
    runs = db["runs"]
    chunks = db["replay_chunks"]
    existing = runs.find_one({"_id": run_id}, {"publishState": 1, "sha256": 1})
    if existing and existing.get("publishState") == "ready":
        if existing.get("sha256") == bundle["sha256"]:
            return "unchanged"
        raise ValueError(f"Run {run_id} already published with different data. Use a new run ID.")
    now = datetime.now(timezone.utc)
    last = events[-1]
    manifest = bundle["runManifest"] or {}
    status = str(manifest.get("status") or "interrupted")
    # The run remains invisible until all chunks are uploaded and checked.
    runs.update_one(
        {"_id": run_id},
        {"$set": {
            "runId": run_id,
            "sourceRunId": bundle["sourceRunId"],
            "owner": bundle["owner"],
            "sha256": bundle["sha256"],
            "publishState": "uploading",
            "status": status,
            "profile": manifest.get("profile"),
            "currentPhase": last.get("phase"),
            "currentAlgorithm": last.get("algorithm"),
            "currentSeed": last.get("seed"),
            "currentTimestep": last.get("timestep"),
            "lastSequence": last["sequence"],
            "eventCount": len(events),
            "runManifest": bundle["runManifest"],
            "selectionPlan": bundle["selectionPlan"],
            "finalSummary": bundle["finalSummary"],
            "verdict": bundle["verdict"],
            "replayManifest": bundle["replayManifest"],
            "uploadedAt": now,
        }},
        upsert=True,
    )
    for offset in range(0, len(events), CHUNK_SIZE):
        number = offset // CHUNK_SIZE
        subset = events[offset : offset + CHUNK_SIZE]
        chunks.replace_one(
            {"_id": f"{run_id}:{number}"},
            {
                "_id": f"{run_id}:{number}",
                "runId": run_id,
                "chunkIndex": number,
                "firstSequence": subset[0]["sequence"],
                "lastSequence": subset[-1]["sequence"],
                "events": subset,
            },
            upsert=True,
        )
    expected_chunks = (len(events) + CHUNK_SIZE - 1) // CHUNK_SIZE
    saved_chunks = list(chunks.find(
        {"runId": run_id}, {"_id": 0, "chunkIndex": 1, "events": 1}
    ).sort("chunkIndex", 1))
    if len(saved_chunks) != expected_chunks or any(
        item["chunkIndex"] != idx for idx, item in enumerate(saved_chunks)
    ) or sum(len(item["events"]) for item in saved_chunks) != len(events):
        raise RuntimeError(f"MongoDB verification failed for {run_id}; run remains unpublished")
    runs.update_one({"_id": run_id, "publishState": "uploading"}, {
        "$set": {"publishState": "ready", "uploadedAt": datetime.now(timezone.utc)}
    })
    return "published"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Publish local CSCEDRL replays into shared MongoDB Atlas")
    parser.add_argument("--owner", required=True, help="Unique collaborator slug, e.g. researcher-a")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--run-id", help="Publish one experiment directory")
    selection.add_argument("--all", action="store_true", help="Publish all completed or interrupted runs with replay data")
    args = parser.parse_args(argv)
    if not VALID_OWNER.fullmatch(args.owner):
        parser.error("--owner must be lowercase letters, digits and hyphens (up to 25 chars)")
    if args.run_id and not VALID_NAME.fullmatch(args.run_id):
        parser.error("--run-id must be a safe experiment directory name")
    load_environment(PROJECT / ".env")
    uri = os.environ.get("CSCEDRL_MONGODB_URI", "").strip()
    if not uri:
        print("Missing CSCEDRL_MONGODB_URI in rl_trading/.env or the shell environment", file=sys.stderr)
        return 2
    try:
        from pymongo import MongoClient
    except ImportError:
        print("Missing pymongo. Install it with: python -m pip install 'pymongo>=4.10,<5'", file=sys.stderr)
        return 2
    paths = [RESULTS / args.run_id] if args.run_id else sorted(RESULTS.iterdir()) if RESULTS.exists() else []
    paths = [path for path in paths if path.is_dir() and (path / "replay/events.jsonl").is_file()]
    if not paths:
        print("No replay directories found under rl_trading/results/experiments", file=sys.stderr)
        return 2
    errors = 0
    with MongoClient(uri, serverSelectionTimeoutMS=8000) as client:
        db = client["cscedrl"]
        db.command("ping")
        db["replay_chunks"].create_index([("runId", 1), ("chunkIndex", 1)])
        for path in paths:
            try:
                bundle = bundle_for_run(path, args.owner)
                status = publish_bundle(db, bundle)
                print(f"{status}: {bundle['runId']} ({len(bundle['events'])} frames)")
            except (OSError, ValueError, RuntimeError) as exc:
                errors += 1
                print(f"ERROR {path.name}: {exc}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
