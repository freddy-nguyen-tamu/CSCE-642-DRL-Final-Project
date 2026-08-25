from __future__ import annotations

import pandas as pd

from rl_trading.data.validator import validate_market_data


MARKET_NUMERIC_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
]


def clean_market_data(data: pd.DataFrame) -> pd.DataFrame:
    """Clean market data and preserve chronology."""
    cleaned = data.copy()

    cleaned["timestamp"] = pd.to_datetime(
        cleaned["timestamp"],
        errors="coerce",
    )

    for column in MARKET_NUMERIC_COLUMNS:
        if column in cleaned.columns:
            cleaned[column] = pd.to_numeric(
                cleaned[column],
                errors="coerce",
            )

    cleaned = cleaned.drop_duplicates()

    cleaned = cleaned.sort_values(
        ["timestamp", "symbol"],
        kind="stable",
    ).reset_index(drop=True)

    validate_market_data(cleaned)

    return cleaned


def clean_macro_data(data: pd.DataFrame) -> pd.DataFrame:
    """Clean macro data and preserve release timing."""
    cleaned = data.copy()

    required = {
        "available_at",
    }

    missing = sorted(required.difference(cleaned.columns))

    if missing:
        raise ValueError(
            f"Missing macro columns: {missing}"
        )

    cleaned["available_at"] = pd.to_datetime(
        cleaned["available_at"],
        errors="coerce",
    )

    if cleaned["available_at"].isna().any():
        raise ValueError(
            "Macro data contains invalid availability timestamps"
        )

    if "timestamp" in cleaned.columns:
        cleaned["timestamp"] = pd.to_datetime(
            cleaned["timestamp"],
            errors="coerce",
        )

        if cleaned["timestamp"].isna().any():
            raise ValueError(
                "Macro data contains invalid observation timestamps"
            )

    cleaned = cleaned.drop_duplicates()

    cleaned = cleaned.sort_values(
        "available_at",
        kind="stable",
    ).reset_index(drop=True)

    return cleaned
