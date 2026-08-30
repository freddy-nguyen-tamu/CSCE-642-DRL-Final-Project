from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_replay_events(
    path: Path,
    *,
    after_sequence: int = 0,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load a deterministic replay slice and validate event ordering."""
    event_path = Path(path)
    if event_path.is_dir():
        event_path = event_path / "events.jsonl"
    if not event_path.exists():
        raise FileNotFoundError(event_path)
    if after_sequence < 0:
        raise ValueError("after_sequence must be nonnegative")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")

    events: list[dict[str, Any]] = []
    previous = 0
    with event_path.open("r", encoding="utf_8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid replay JSON on line {line_number}"
                ) from exc

            sequence = int(event.get("sequence", -1))
            if sequence <= previous:
                raise ValueError(
                    "Replay event sequence must be strictly increasing"
                )
            previous = sequence
            if sequence <= after_sequence:
                continue
            events.append(event)
            if limit is not None and len(events) >= limit:
                break

    return events
