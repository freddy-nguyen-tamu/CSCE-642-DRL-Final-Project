
from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path

import pandas as pd
from pandas.tseries.offsets import BDay

from rl_trading.data.sources.http import get_json


URL = "https://api.stlouisfed.org/fred/series/observations"

# FRED JSON requests allow at most 2,000 vintage dates. A real-time window
# cannot contain more vintage dates than calendar dates, so 1,000-day chunks
# leave a wide safety margin while keeping the number of requests modest.
MAX_REALTIME_DAYS_PER_REQUEST = 1000


def _build_realtime_windows(
    start_date: str,
    end_date: str,
) -> list[tuple[str, str]]:
    """Split a research period into bounded, gap-free FRED real-time windows."""
    try:
        start = pd.Timestamp(start_date).normalize()
        end = pd.Timestamp(end_date).normalize()
    except (TypeError, ValueError) as exc:
        raise ValueError("FRED dates must be valid dates") from exc

    if start > end:
        raise ValueError("FRED start_date must be on or before end_date")

    windows: list[tuple[str, str]] = []
    cursor = start
    width = timedelta(
        days=int(MAX_REALTIME_DAYS_PER_REQUEST) - 1
    )
    one_day = timedelta(days=1)

    while cursor <= end:
        window_end = min(
            cursor + width,
            end,
        )
        windows.append(
            (
                cursor.date().isoformat(),
                window_end.date().isoformat(),
            )
        )
        cursor = window_end + one_day

    return windows


def fetch_macro_data(
    series_ids: list[str],
    start_date: str,
    end_date: str,
    output_dir: Path,
    *,
    release_lag_business_days: int = 1,
    realtime_start_date: str | None = None,
) -> pd.DataFrame:
    """Fetch initial releases, optionally limiting when an observation was first published."""
    api_key = os.environ.get("FRED_API_KEY")
    if not api_key:
        raise RuntimeError("FRED_API_KEY is required")

    if not series_ids:
        raise ValueError("series_ids must not be empty")

    if release_lag_business_days < 0:
        raise ValueError("release lag must be nonnegative")

    realtime_windows = _build_realtime_windows(
        realtime_start_date or start_date,
        end_date,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    events: list[tuple[pd.Timestamp, str, float]] = []
    raw_rows: list[dict] = []
    seen_releases: set[
        tuple[str, pd.Timestamp, pd.Timestamp]
    ] = set()

    for series_id in series_ids:
        for realtime_start, realtime_end in realtime_windows:
            payload = get_json(
                URL,
                params={
                    "series_id": series_id,
                    "api_key": api_key,
                    "file_type": "json",
                    "output_type": 4,
                    "observation_start": start_date,
                    "observation_end": end_date,
                    "realtime_start": realtime_start,
                    "realtime_end": realtime_end,
                    "sort_order": "asc",
                    "limit": 100000,
                },
            )

            for observation in payload.get(
                "observations",
                [],
            ):
                value = observation.get("value")
                if value in (
                    None,
                    ".",
                ):
                    continue

                initial_release_at = pd.Timestamp(
                    observation["realtime_start"]
                ).normalize()
                observation_timestamp = pd.Timestamp(
                    observation["date"]
                ).normalize()
                release_key = (
                    series_id,
                    observation_timestamp,
                    initial_release_at,
                )

                if release_key in seen_releases:
                    continue

                seen_releases.add(release_key)

                available_at = (
                    initial_release_at
                    + BDay(release_lag_business_days)
                ).normalize()
                numeric_value = float(value)

                raw_rows.append(
                    {
                        "series_id": series_id,
                        "timestamp": observation_timestamp,
                        "initial_release_at": initial_release_at,
                        "available_at": available_at,
                        "value": numeric_value,
                    }
                )
                events.append(
                    (
                        available_at,
                        series_id,
                        numeric_value,
                    )
                )

    if not events:
        raise ValueError(
            "FRED returned no initial-release observations"
        )

    raw_frame = pd.DataFrame(raw_rows).sort_values(
        ["available_at", "series_id", "timestamp"],
        kind="stable",
    )
    raw_frame.to_csv(
        output_dir / "macro_initial_releases.csv",
        index=False,
    )

    event_frame = pd.DataFrame(
        events,
        columns=[
            "available_at",
            "series_id",
            "value",
        ],
    )
    wide = (
        event_frame.pivot_table(
            index="available_at",
            columns="series_id",
            values="value",
            aggfunc="last",
        )
        .sort_index()
        .ffill()
        .reset_index()
    )

    for series_id in series_ids:
        if series_id not in wide.columns:
            wide[series_id] = float("nan")

    wide = wide[
        [
            "available_at",
            *series_ids,
        ]
    ]
    wide.to_csv(
        output_dir / "macro.csv",
        index=False,
    )

    return wide
