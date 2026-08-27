from __future__ import annotations

import pandas as pd
import pytest

from rl_trading.evaluation.benchmark import (
    compare_results,
)


def make_history(
    name: str,
    values: list[float],
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2026-01-01",
                periods=len(values),
                freq="D",
            ),
            "portfolio_value": values,
            "strategy_name": name,
        }
    )


@pytest.mark.evaluation
@pytest.mark.integration
def test_compare_results_returns_one_row_per_strategy() -> None:
    comparison = compare_results(
        {
            "first": make_history(
                "first",
                [
                    100.0,
                    101.0,
                    102.0,
                ],
            ),
            "second": make_history(
                "second",
                [
                    100.0,
                    99.0,
                    101.0,
                ],
            ),
        },
        periods_per_year=2,
    )

    assert set(
        comparison[
            "strategy_name"
        ]
    ) == {
        "first",
        "second",
    }

    assert "sharpe_ratio" in (
        comparison.columns
    )

    assert "maximum_drawdown" in (
        comparison.columns
    )


@pytest.mark.evaluation
@pytest.mark.negative
def test_compare_results_rejects_mismatched_dates() -> None:
    first = make_history(
        "first",
        [
            100.0,
            101.0,
            102.0,
        ],
    )

    second = make_history(
        "second",
        [
            100.0,
            101.0,
            102.0,
        ],
    )

    second.loc[
        2,
        "timestamp",
    ] = pd.Timestamp(
        "2026-02-01"
    )

    with pytest.raises(
        ValueError,
        match="identical timestamps",
    ):
        compare_results(
            {
                "first": first,
                "second": second,
            }
        )