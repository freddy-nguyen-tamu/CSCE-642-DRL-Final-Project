from __future__ import annotations

import pandas as pd


def align_sources(
    market: pd.DataFrame,
    macro: pd.DataFrame | None = None,
    fundamentals: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Align sources and respect information availability."""
    if "timestamp" not in market.columns:
        raise ValueError("Market data needs timestamp")

    aligned = market.copy()

    aligned["timestamp"] = pd.to_datetime(
        aligned["timestamp"],
        errors="coerce",
    )

    if aligned["timestamp"].isna().any():
        raise ValueError("Market data has invalid timestamps")

    aligned = aligned.sort_values(
        "timestamp",
        kind="stable",
    ).reset_index(drop=True)

    if macro is not None:
        macro_data = macro.copy()

        if "available_at" not in macro_data.columns:
            raise ValueError(
                "Macro data needs available_at"
            )

        macro_data["available_at"] = pd.to_datetime(
            macro_data["available_at"],
            errors="coerce",
        )

        if macro_data["available_at"].isna().any():
            raise ValueError(
                "Macro data has invalid available_at values"
            )

        macro_data = macro_data.sort_values(
            "available_at",
            kind="stable",
        )

        aligned = pd.merge_asof(
            aligned,
            macro_data,
            left_on="timestamp",
            right_on="available_at",
            direction="backward",
        )

    if fundamentals is not None:
        if "symbol" not in aligned.columns:
            raise ValueError(
                "Market data needs symbol for fundamentals"
            )

        fundamental_data = fundamentals.copy()

        required = {
            "symbol",
            "available_at",
        }

        missing = sorted(
            required.difference(fundamental_data.columns)
        )

        if missing:
            raise ValueError(
                f"Missing fundamental columns: {missing}"
            )

        fundamental_data["available_at"] = pd.to_datetime(
            fundamental_data["available_at"],
            errors="coerce",
        )

        if fundamental_data["available_at"].isna().any():
            raise ValueError(
                "Fundamental data has invalid available_at values"
            )

        left = aligned.sort_values(
            ["timestamp", "symbol"],
            kind="stable",
        )

        right = fundamental_data.sort_values(
            ["available_at", "symbol"],
            kind="stable",
        )

        aligned = pd.merge_asof(
            left,
            right,
            left_on="timestamp",
            right_on="available_at",
            by="symbol",
            direction="backward",
            suffixes=("", "_fundamental"),
        )

    return aligned.reset_index(drop=True)
