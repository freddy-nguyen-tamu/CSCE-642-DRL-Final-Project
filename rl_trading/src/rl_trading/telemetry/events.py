from __future__ import annotations

import hashlib
import json
import math
import os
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
                **_clean_payload(payload),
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
        return event

    def _post_best_effort(self, event: dict[str, Any]) -> None:
        if not self.ingest_url:
            return
        try:
            requests.post(
                self.ingest_url,
                json=event,
                timeout=0.25,
            ).raise_for_status()
        except requests.RequestException:
            # The filesystem recording is authoritative; visualization must
            # never be allowed to interrupt model training.
            return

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
        return manifest
