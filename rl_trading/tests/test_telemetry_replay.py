from __future__ import annotations

import hashlib
import json

import pytest

from rl_trading.telemetry.events import TrainingEventRecorder
from rl_trading.telemetry.replay import load_replay_events


def test_training_events_are_append_only_and_replayable(tmp_path) -> None:
    recorder = TrainingEventRecorder(tmp_path, "demo")
    first = recorder.record(
        "training_step",
        phase="development",
        algorithm="ppo",
        seed=42,
        timestep=1000,
        latest_reward=-0.2,
    )
    second = recorder.record(
        "validation_evaluation",
        phase="development",
        algorithm="ppo",
        seed=42,
        timestep=5000,
        sharpe_ratio=0.75,
    )
    manifest = recorder.finalize()

    events = load_replay_events(tmp_path / "replay")
    assert [event["sequence"] for event in events] == [1, 2]
    assert first["sequence"] < second["sequence"]
    assert events[0]["latest_reward"] == -0.2
    assert manifest["event_count"] == 2
    assert manifest["replay_complete"] is True
    assert manifest["sha256"] == hashlib.sha256(
        (tmp_path / "replay" / "events.jsonl").read_bytes()
    ).hexdigest()


def test_replay_loader_rejects_nonmonotonic_sequence(tmp_path) -> None:
    replay_dir = tmp_path / "replay"
    replay_dir.mkdir()
    path = replay_dir / "events.jsonl"
    path.write_text(
        json.dumps({"sequence": 2}) + "\n" + json.dumps({"sequence": 1}) + "\n",
        encoding="utf_8",
    )

    with pytest.raises(ValueError, match="strictly increasing"):
        load_replay_events(path)
