from __future__ import annotations

import pandas as pd


MACRO_SERIES = [
    "DFF",
    "DGS10",
    "UNRATE",
    "CPIAUCSL",
    "INDPRO",
]

RATE_LEVEL_SERIES = {
    "DFF",
    "DGS10",
    "UNRATE",
}


def add_macro_features(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """Add point-in-time macro changes without using future releases."""
    working = data.sort_values(
        ["symbol", "timestamp"],
        kind="stable",
    ).copy()

    for column in MACRO_SERIES:
        if column not in working.columns:
            continue

        grouped = working.groupby(
            "symbol",
            sort=False,
        )[column]

        if column in RATE_LEVEL_SERIES:
            working[f"{column}_change_20d"] = grouped.diff(
                periods=20
            )
        else:
            working[f"{column}_change_20d"] = grouped.pct_change(
                periods=20,
                fill_method=None,
            )

    if {
        "DGS10",
        "DFF",
    }.issubset(working.columns):
        working["yield_spread"] = (
            working["DGS10"] - working["DFF"]
        )

    return working
