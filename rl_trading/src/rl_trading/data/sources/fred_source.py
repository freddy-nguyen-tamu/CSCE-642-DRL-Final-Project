from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from pandas.tseries.offsets import BDay

from rl_trading.data.sources.http import get_json


URL = "https://api.stlouisfed.org/fred/series/observations"
FULL_REALTIME_START = "1776-07-04"


def fetch_macro_data(
    series_ids: list[str],
    start_date: str,
    end_date: str,
    output_dir: Path,
    *,
    release_lag_business_days: int = 1,
) -> pd.DataFrame:
    """Fetch FRED initial releases and expose values only after availability."""
    api_key = os.environ.get("FRED_API_KEY")
    if not api_key:
        raise RuntimeError("FRED_API_KEY is required")

    if not series_ids:
        raise ValueError("series_ids must not be empty")

    if release_lag_business_days < 0:
        raise ValueError("release lag must be nonnegative")

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    events: list[tuple[pd.Timestamp, str, float]] = []
    raw_rows: list[dict] = []

    for series_id in series_ids:
        payload = get_json(
            URL,
            params={
                "series_id": series_id,
                "api_key": api_key,
                "file_type": "json",
                "output_type": 4,
                "observation_start": start_date,
                "observation_end": end_date,
                "realtime_start": FULL_REALTIME_START,
                "realtime_end": end_date,
                "sort_order": "asc",
                "limit": 100000,
            },
        )

        for observation in payload.get("observations", []):
            value = observation.get("value")
            if value in (
                None,
                ".",
            ):
                continue

            initial_release_at = pd.Timestamp(
                observation["realtime_start"]
            ).normalize()
            available_at = (
                initial_release_at
                + BDay(release_lag_business_days)
            ).normalize()

            numeric_value = float(value)
            observation_timestamp = pd.Timestamp(
                observation["date"]
            ).normalize()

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
