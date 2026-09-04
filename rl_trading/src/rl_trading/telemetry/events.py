from __future__ import annotations

import hashlib
import json
import math
import os
import queue
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (pd.Timestamp, datetime)):
        timestamp = pd.Timestamp(value)
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize("UTC")
        return timestamp.isoformat()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _clean_payload(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): _clean_payload(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_clean_payload(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_clean_payload(item) for item in value.tolist()]
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.floating, float)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, (pd.Timestamp, datetime)):
        return _json_default(value)
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, bool)):
        return value
    return str(value)


_RESERVED_EVENT_KEYS = {
    "schema_version",
    "sequence",
    "occurred_at_utc",
    "run_id",
    "event_type",
    "phase",
    "algorithm",
    "seed",
    "timestep",
}


def _clean_event_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        key: _clean_payload(value)
        for key, value in payload.items()
        if key not in _RESERVED_EVENT_KEYS
    }


def _format_console_number(value: Any, *, digits: int = 5) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(number):
        return "—"
    return f"{number:.{digits}f}"


def _format_console_event(event: dict[str, Any]) -> str | None:
    event_type = str(event.get("event_type") or "")
    algorithm = str(event.get("algorithm") or "").upper()
    seed = event.get("seed")
    timestep = event.get("timestep")
    phase = str(event.get("phase") or "workflow")

    context = phase
    if algorithm:
        context += f" {algorithm}"
    if seed is not None:
        context += f" seed {seed}"

    if event_type == "training_step":
        try:
            step_every = int(
                os.environ.get("CSCEDRL_CONSOLE_STEP_EVERY", "5000") or "5000"
            )
        except ValueError:
            step_every = 5000
        if step_every < 1:
            step_every = 5000
        if timestep is None or int(timestep) % step_every != 0:
            return None
        return (
            f"{context} | step {int(timestep):,} | "
            f"reward100={_format_console_number(event.get('mean_reward_100'))} | "
            f"latest={_format_console_number(event.get('latest_reward'))} | "
            f"value={_format_console_number(event.get('portfolio_value'), digits=2)}"
        )

    if event_type == "validation_evaluation":
        return (
            f"{context} | validation step {int(timestep or 0):,} | "
            f"Sharpe={_format_console_number(event.get('sharpe_ratio'), digits=3)} | "
            f"return={_format_console_number(event.get('total_return'), digits=4)} | "
            f"drawdown={_format_console_number(event.get('maximum_drawdown'), digits=4)} | "
            f"improved={bool(event.get('improved'))}"
        )

    labels = {
        "run_started": "experiment started",
        "development_run_started": "development run started",
        "training_started": "training started",
        "training_finished": "training finished",
        "development_run_finished": "development run finished",
        "validation_plateau": "validation plateau observed; training continues",
        "selection_frozen": "validation selection frozen",
        "frozen_test_opened": "frozen test opened",
        "refit_run_started": "final refit started",
        "frozen_test_seed_result": "frozen-test seed evaluated",
        "baseline_result": "baseline evaluated",
        "outperformance_verdict": "outperformance verdict calculated",
        "run_complete": "experiment complete",
        "run_failed": "experiment failed",
        "run_interrupted": "experiment interrupted by user",
    }
    label = labels.get(event_type)
    if label is None:
        return None

    suffix = ""
    if timestep is not None:
        suffix += f" | step {int(timestep):,}"
    if event_type == "development_run_finished":
        best = event.get("best_validation_sharpe")
        suffix += f" | best validation Sharpe={_format_console_number(best, digits=3)}"
    if event_type == "run_failed":
        suffix += f" | {event.get('error_type')}: {event.get('error_message')}"
    return f"{context} | {label}{suffix}"


class TrainingEventRecorder:
    """Append-only JSONL recorder used for live visualization and later replay."""

    def __init__(
        self,
        run_dir: Path,
        run_id: str,
        *,
        ingest_url: str | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = str(run_id)
        self.replay_dir = self.run_dir / "replay"
        self.replay_dir.mkdir(parents=True, exist_ok=True)
        self.event_path = self.replay_dir / "events.jsonl"
        self.manifest_path = self.replay_dir / "replay_manifest.json"
        self._lock = threading.Lock()
        self._sequence = 0
        self._count = 0
        self._first_occurred_at: str | None = None
        self._last_occurred_at: str | None = None
        self.ingest_url = (
            ingest_url
            or os.environ.get("VISUALIZER_INGEST_URL")
            or None
        )
        self.console_progress = (
            str(os.environ.get("CSCEDRL_CONSOLE_PROGRESS", "1")).strip().lower()
            not in {"0", "false", "no", "off"}
        )
        self._ingest_queue: queue.Queue[dict[str, Any] | None] | None = None
        self._ingest_thread: threading.Thread | None = None
        if self.ingest_url:
            self._ingest_queue = queue.Queue(maxsize=32)
            self._ingest_thread = threading.Thread(
                target=self._ingest_worker,
                name=f"cscedrl-live-ingest-{self.run_id}",
                daemon=True,
            )
            self._ingest_thread.start()

        if self.event_path.exists() and self.event_path.stat().st_size:
            raise FileExistsError(
                f"Replay event log already exists and will not be overwritten: {self.event_path}"
            )

    def record(
        self,
        event_type: str,
        *,
        phase: str | None = None,
        algorithm: str | None = None,
        seed: int | None = None,
        timestep: int | None = None,
        **payload: Any,
    ) -> dict[str, Any]:
        if not event_type:
            raise ValueError("event_type must not be empty")

        occurred_at = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._sequence += 1
            event = {
                "schema_version": 1,
                "sequence": self._sequence,
                "occurred_at_utc": occurred_at,
                "run_id": self.run_id,
                "event_type": str(event_type),
                "phase": phase,
                "algorithm": algorithm,
                "seed": int(seed) if seed is not None else None,
                "timestep": int(timestep) if timestep is not None else None,
                **_clean_event_payload(payload),
            }
            encoded = json.dumps(
                event,
                sort_keys=True,
                default=_json_default,
                separators=(",", ":"),
            )
            with self.event_path.open("a", encoding="utf_8") as handle:
                handle.write(encoded)
                handle.write("\n")
                handle.flush()

            self._count += 1
            if self._first_occurred_at is None:
                self._first_occurred_at = occurred_at
            self._last_occurred_at = occurred_at

        self._post_best_effort(event)
        if self.console_progress:
            line = _format_console_event(event)
            if line:
                print(f"[training] {line}", flush=True)
        return event

    def _post_best_effort(self, event: dict[str, Any]) -> None:
        """Queue live delivery so visualization can never stall training."""
        if self._ingest_queue is None:
            return
        try:
            self._ingest_queue.put_nowait(event)
        except queue.Full:
            # The JSONL file remains authoritative and the Spring scanner
            # catches up from disk if the live HTTP path falls behind.
            return

    def _ingest_worker(self) -> None:
        if self._ingest_queue is None or not self.ingest_url:
            return
        session = requests.Session()
        try:
            while True:
                event = self._ingest_queue.get()
                try:
                    if event is None:
                        return
                    try:
                        session.post(
                            self.ingest_url,
                            json=event,
                            timeout=0.2,
                        ).raise_for_status()
                    except requests.RequestException:
                        pass
                finally:
                    self._ingest_queue.task_done()
        finally:
            session.close()

    def _stop_ingest_worker(self) -> None:
        if self._ingest_queue is None or self._ingest_thread is None:
            return
        try:
            self._ingest_queue.put_nowait(None)
        except queue.Full:
            return
        self._ingest_thread.join(timeout=0.5)

    def finalize(self, *, replay_complete: bool = True) -> dict[str, Any]:
        if not self.event_path.exists():
            self.event_path.touch()

        digest = hashlib.sha256(
            self.event_path.read_bytes()
        ).hexdigest()
        manifest = {
            "schema_version": 1,
            "run_id": self.run_id,
            "event_file": self.event_path.name,
            "event_count": int(self._count),
            "first_occurred_at_utc": self._first_occurred_at,
            "last_occurred_at_utc": self._last_occurred_at,
            "sha256": digest,
            "replay_complete": bool(replay_complete),
        }
        self.manifest_path.write_text(
            json.dumps(manifest, indent=2),
            encoding="utf_8",
        )
        self._stop_ingest_worker()
        return manifest
