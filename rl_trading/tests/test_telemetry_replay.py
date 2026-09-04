from __future__ import annotations

import hashlib
import json
import threading
import time

import pytest

from rl_trading.telemetry import events as event_module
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


def test_training_progress_is_visible_without_spamming_every_event(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.setenv("CSCEDRL_CONSOLE_PROGRESS", "1")
    monkeypatch.setenv("CSCEDRL_CONSOLE_STEP_EVERY", "5000")

    recorder = TrainingEventRecorder(tmp_path, "console-demo")
    recorder.record(
        "training_step",
        phase="development",
        algorithm="ppo",
        seed=7,
        timestep=1000,
        mean_reward_100=0.01,
    )
    assert capsys.readouterr().out == ""

    recorder.record(
        "training_step",
        phase="development",
        algorithm="ppo",
        seed=7,
        timestep=5000,
        mean_reward_100=0.02,
        latest_reward=-0.01,
        portfolio_value=101234.5,
    )
    output = capsys.readouterr().out
    assert "[training]" in output
    assert "PPO seed 7" in output
    assert "step 5,000" in output
    assert "reward100=0.02000" in output

def test_live_visualizer_delivery_never_blocks_training(tmp_path, monkeypatch) -> None:
    started = threading.Event()
    release = threading.Event()

    class Response:
        def raise_for_status(self) -> None:
            return None

    class SlowSession:
        def post(self, *args, **kwargs):
            started.set()
            release.wait(timeout=1.0)
            return Response()

        def close(self) -> None:
            return None

    monkeypatch.setattr(event_module.requests, "Session", SlowSession)
    recorder = TrainingEventRecorder(
        tmp_path,
        "async-live",
        ingest_url="http://127.0.0.1:8080/api/ingest",
    )

    began = time.perf_counter()
    recorder.record(
        "training_step",
        phase="development",
        algorithm="ppo",
        seed=7,
        timestep=250,
        mean_reward_100=0.01,
    )
    elapsed = time.perf_counter() - began

    assert elapsed < 0.1
    assert started.wait(timeout=0.5)
    release.set()
    recorder.finalize()

def test_reserved_event_context_cannot_be_overwritten_by_payload() -> None:
    cleaned = event_module._clean_event_payload(
        {
            "seed": 999,
            "run_id": "wrong-run",
            "event_type": "wrong-event",
            "phase": "wrong-phase",
            "timestep": 999999,
            "latest_reward": 0.25,
        }
    )

    assert cleaned == {"latest_reward": 0.25}

