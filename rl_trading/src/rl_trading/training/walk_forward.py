from __future__ import annotations

import pandas as pd


def build_walk_forward_windows(
    data: pd.DataFrame,
    *,
    initial_train_end: str,
    test_months: int = 6,
) -> list[dict[str, object]]:
    """Build expanding chronological train/test windows without date warnings."""
    if test_months < 1:
        raise ValueError("test_months must be positive")
    if "timestamp" not in data.columns:
        raise ValueError("data must contain timestamp")

    timestamps = pd.to_datetime(data["timestamp"], errors="coerce")
    if timestamps.isna().any():
        raise ValueError("data contains invalid timestamps")

    train_end = pd.Timestamp(initial_train_end)
    last_timestamp = pd.Timestamp(timestamps.max())
    windows: list[dict[str, object]] = []

    while train_end < last_timestamp:
        test_start = train_end + pd.offsets.Day(1)
        test_end = pd.Timestamp(
            min(
                train_end + pd.DateOffset(months=test_months),
                last_timestamp,
            )
        )
        train = data.loc[timestamps <= train_end].copy()
        test = data.loc[
            (timestamps >= test_start)
            & (timestamps <= test_end)
        ].copy()
        if not train.empty and not test.empty:
            windows.append(
                {
                    "train_end": train_end,
                    "test_start": test_start,
                    "test_end": test_end,
                    "train": train,
                    "test": test,
                }
            )
        if test_end <= train_end:
            break
        train_end = test_end

    return windows
