from __future__ import annotations

import pandas as pd


MOMENTUM_WINDOWS = [
    20,
    50,
    200,
]


def add_momentum_features(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """Add momentum features and use trailing windows."""
    required = {
        "timestamp",
        "symbol",
        "close",
    }

    missing = sorted(required.difference(data.columns))

    if missing:
        raise ValueError(
            f"Missing momentum feature columns: {missing}"
        )

    result = data.copy()

    result = result.sort_values(
        ["symbol", "timestamp"],
        kind="stable",
    ).reset_index(drop=True)

    for window in MOMENTUM_WINDOWS:
        moving_average = (
            result.groupby(
                "symbol",
                sort=False,
            )["close"]
            .transform(
                lambda values: values.rolling(
                    window=window,
                    min_periods=window,
                ).mean()
            )
        )

        result[f"price_vs_sma{window}"] = (
            result["close"] / moving_average
        ) - 1.0

    return result
