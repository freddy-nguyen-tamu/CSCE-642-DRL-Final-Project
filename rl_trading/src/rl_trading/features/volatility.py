from __future__ import annotations

import pandas as pd


VOLATILITY_WINDOWS = [
    10,
    20,
    60,
]


def add_volatility_features(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """Add volatility and use trailing returns."""
    required = {
        "timestamp",
        "symbol",
        "close",
    }

    missing = sorted(required.difference(data.columns))

    if missing:
        raise ValueError(
            f"Missing volatility feature columns: {missing}"
        )

    result = data.copy()

    result = result.sort_values(
        ["symbol", "timestamp"],
        kind="stable",
    ).reset_index(drop=True)

    one_day_return = (
        result.groupby(
            "symbol",
            sort=False,
        )["close"]
        .pct_change(
            periods=1,
            fill_method=None,
        )
    )

    for window in VOLATILITY_WINDOWS:
        result[f"volatility_{window}d"] = (
            one_day_return.groupby(
                result["symbol"],
                sort=False,
            )
            .transform(
                lambda values: values.rolling(
                    window=window,
                    min_periods=window,
                ).std()
            )
        )

    return result
