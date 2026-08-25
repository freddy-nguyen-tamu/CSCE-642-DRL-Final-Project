from __future__ import annotations

import pandas as pd


RETURN_WINDOWS = [
    1,
    5,
    20,
]


def add_return_features(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """Add returns and use past prices only."""
    required = {
        "timestamp",
        "symbol",
        "close",
    }

    missing = sorted(required.difference(data.columns))

    if missing:
        raise ValueError(
            f"Missing return feature columns: {missing}"
        )

    result = data.copy()

    result["timestamp"] = pd.to_datetime(
        result["timestamp"],
        errors="coerce",
    )

    result = result.sort_values(
        ["symbol", "timestamp"],
        kind="stable",
    ).reset_index(drop=True)

    grouped_close = result.groupby(
        "symbol",
        sort=False,
    )["close"]

    for window in RETURN_WINDOWS:
        result[f"return_{window}d"] = grouped_close.pct_change(
            periods=window,
            fill_method=None,
        )

    return result
