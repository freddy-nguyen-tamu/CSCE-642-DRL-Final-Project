from __future__ import annotations

import pandas as pd

from rl_trading.evaluation.metrics import (
    calculate_metrics,
)


def compare_results(
    strategy_results: dict[
        str,
        pd.DataFrame,
    ],
    *,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> pd.DataFrame:
    """Compare strategies and require identical evaluation dates."""
    if not strategy_results:
        raise ValueError(
            "strategy_results must not be empty"
        )

    expected_timestamps = None
    rows = []

    for strategy_name, history in (
        strategy_results.items()
    ):
        if "timestamp" not in history.columns:
            raise ValueError(
                f"{strategy_name} is missing timestamp"
            )

        timestamps = pd.to_datetime(
            history["timestamp"],
            errors="coerce",
        )

        if timestamps.isna().any():
            raise ValueError(
                f"{strategy_name} has invalid timestamps"
            )

        timestamp_tuple = tuple(
            timestamps.sort_values()
        )

        if expected_timestamps is None:
            expected_timestamps = (
                timestamp_tuple
            )
        elif (
            timestamp_tuple
            != expected_timestamps
        ):
            raise ValueError(
                "Strategies must use identical timestamps"
            )

        metrics = calculate_metrics(
            history,
            periods_per_year=periods_per_year,
            risk_free_rate=risk_free_rate,
        )

        rows.append(
            {
                "strategy_name": strategy_name,
                **metrics,
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values(
            "strategy_name",
            kind="stable",
        )
        .reset_index(
            drop=True
        )
    )