from __future__ import annotations

import pandas as pd


def chronological_split(
    data: pd.DataFrame,
    train_end: str,
    validation_end: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split chronologically and avoid random sampling."""
    if "timestamp" not in data.columns:
        raise ValueError("Missing timestamp column")

    train_boundary = pd.Timestamp(train_end)
    validation_boundary = pd.Timestamp(validation_end)

    if train_boundary >= validation_boundary:
        raise ValueError(
            "train_end must be before validation_end"
        )

    working = data.copy()

    working["timestamp"] = pd.to_datetime(
        working["timestamp"],
        errors="coerce",
    )

    if working["timestamp"].isna().any():
        raise ValueError("Invalid timestamp values")

    working = working.sort_values(
        ["timestamp", "symbol"]
        if "symbol" in working.columns
        else ["timestamp"],
        kind="stable",
    ).reset_index(drop=True)

    train = working.loc[
        working["timestamp"] <= train_boundary
    ].copy()

    validation = working.loc[
        (working["timestamp"] > train_boundary)
        & (working["timestamp"] <= validation_boundary)
    ].copy()

    test = working.loc[
        working["timestamp"] > validation_boundary
    ].copy()

    if train.empty:
        raise ValueError("Training split is empty")

    if validation.empty:
        raise ValueError("Validation split is empty")

    if test.empty:
        raise ValueError("Test split is empty")

    return train, validation, test
