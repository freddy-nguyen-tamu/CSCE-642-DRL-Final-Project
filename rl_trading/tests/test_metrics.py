from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rl_trading.evaluation.metrics import (
    calculate_metrics,
)


@pytest.fixture
def hand_calculated_history() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2026-01-01",
                periods=3,
                freq="D",
            ),
            "portfolio_value": [
                100.0,
                120.0,
                108.0,
            ],
            "turnover": [
                0.0,
                0.3,
                0.2,
            ],
            "transaction_cost": [
                0.0,
                1.0,
                2.0,
            ],
            "benchmark_return": [
                np.nan,
                0.20,
                -0.10,
            ],
        }
    )


@pytest.mark.evaluation
@pytest.mark.unit
def test_metrics_match_hand_calculated_returns(
    hand_calculated_history: pd.DataFrame,
) -> None:
    metrics = calculate_metrics(
        hand_calculated_history,
        periods_per_year=2,
    )

    assert metrics[
        "total_return"
    ] == pytest.approx(
        0.08
    )

    assert metrics[
        "cagr"
    ] == pytest.approx(
        0.08
    )

    assert metrics[
        "annualized_return"
    ] == pytest.approx(
        0.10
    )

    assert metrics[
        "annualized_volatility"
    ] == pytest.approx(
        0.30
    )

    assert metrics[
        "sharpe_ratio"
    ] == pytest.approx(
        1.0 / 3.0
    )

    assert metrics[
        "sortino_ratio"
    ] == pytest.approx(
        1.0
    )


@pytest.mark.evaluation
@pytest.mark.unit
def test_metrics_match_hand_calculated_drawdown_and_costs(
    hand_calculated_history: pd.DataFrame,
) -> None:
    metrics = calculate_metrics(
        hand_calculated_history,
        periods_per_year=2,
    )

    assert metrics[
        "maximum_drawdown"
    ] == pytest.approx(
        0.10
    )

    assert metrics[
        "calmar_ratio"
    ] == pytest.approx(
        0.80
    )

    assert metrics[
        "turnover"
    ] == pytest.approx(
        0.50
    )

    assert metrics[
        "transaction_costs"
    ] == pytest.approx(
        3.0
    )

    assert metrics[
        "win_rate"
    ] == pytest.approx(
        0.50
    )


@pytest.mark.evaluation
@pytest.mark.unit
def test_metrics_match_identical_benchmark(
    hand_calculated_history: pd.DataFrame,
) -> None:
    metrics = calculate_metrics(
        hand_calculated_history,
        periods_per_year=2,
    )

    assert metrics[
        "beta_to_benchmark"
    ] == pytest.approx(
        1.0
    )

    assert metrics[
        "correlation_to_benchmark"
    ] == pytest.approx(
        1.0
    )


@pytest.mark.evaluation
@pytest.mark.contract
def test_metrics_return_all_expected_fields(
    hand_calculated_history: pd.DataFrame,
) -> None:
    metrics = calculate_metrics(
        hand_calculated_history,
        periods_per_year=2,
    )

    expected = {
        "total_return",
        "cagr",
        "annualized_return",
        "annualized_volatility",
        "sharpe_ratio",
        "sortino_ratio",
        "calmar_ratio",
        "maximum_drawdown",
        "turnover",
        "transaction_costs",
        "win_rate",
        "beta_to_benchmark",
        "correlation_to_benchmark",
    }

    assert set(
        metrics
    ) == expected


@pytest.mark.evaluation
@pytest.mark.negative
def test_metrics_reject_nonpositive_portfolio_values() -> None:
    history = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2026-01-01",
                periods=2,
                freq="D",
            ),
            "portfolio_value": [
                100.0,
                0.0,
            ],
        }
    )

    with pytest.raises(
        ValueError,
        match="positive",
    ):
        calculate_metrics(
            history
        )


@pytest.mark.evaluation
@pytest.mark.boundary
def test_flat_history_returns_nan_for_undefined_ratios() -> None:
    history = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2026-01-01",
                periods=4,
                freq="D",
            ),
            "portfolio_value": [
                100.0,
                100.0,
                100.0,
                100.0,
            ],
        }
    )

    metrics = calculate_metrics(
        history
    )

    assert metrics[
        "total_return"
    ] == 0.0

    assert metrics[
        "maximum_drawdown"
    ] == 0.0

    assert np.isnan(
        metrics[
            "sharpe_ratio"
        ]
    )

    assert np.isnan(
        metrics[
            "sortino_ratio"
        ]
    )

    assert np.isnan(
        metrics[
            "calmar_ratio"
        ]
    )