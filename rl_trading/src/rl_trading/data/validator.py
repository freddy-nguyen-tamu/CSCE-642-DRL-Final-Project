from __future__ import annotations

import numpy as np
import pandas as pd

from rl_trading.data.schemas import REQUIRED_MARKET_COLUMNS


PRICE_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
]


def validate_market_data(data: pd.DataFrame) -> None:
    """Validate market data and fail before training."""
    if data.empty:
        raise ValueError("Market data is empty")

    missing = [
        column
        for column in REQUIRED_MARKET_COLUMNS
        if column not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing market columns: {missing}")

    timestamps = pd.to_datetime(
        data["timestamp"],
        errors="coerce",
    )

    if timestamps.isna().any():
        raise ValueError("Market data contains invalid timestamps")

    symbols = data["symbol"].astype("string")

    if symbols.isna().any():
        raise ValueError("Market data contains missing symbols")

    if symbols.str.strip().eq("").any():
        raise ValueError("Market data contains empty symbols")

    numeric_columns = PRICE_COLUMNS + ["volume"]

    numeric = data[numeric_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )

    if numeric.isna().any().any():
        raise ValueError("Market data contains invalid numeric values")

    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Market data contains nonfinite values")

    if numeric[PRICE_COLUMNS].le(0.0).any().any():
        raise ValueError("Market prices must be positive")

    if numeric["volume"].lt(0.0).any():
        raise ValueError("Market volume must not be negative")

    if numeric["high"].lt(
        numeric[["open", "close", "low"]].max(axis=1)
    ).any():
        raise ValueError("High price is inconsistent")

    if numeric["low"].gt(
        numeric[["open", "close", "high"]].min(axis=1)
    ).any():
        raise ValueError("Low price is inconsistent")

    keys = pd.DataFrame(
        {
            "timestamp": timestamps,
            "symbol": symbols,
        }
    )

    if keys.duplicated(
        subset=["timestamp", "symbol"]
    ).any():
        raise ValueError(
            "Duplicate timestamp and symbol rows are not allowed"
        )
