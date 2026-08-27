from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rl_trading.baselines.buy_and_hold import (
    run_buy_and_hold,
)
from rl_trading.baselines.equal_weight import (
    run_equal_weight,
)
from rl_trading.baselines.mean_variance import (
    calculate_mean_variance_weights,
    run_mean_variance,
)
from rl_trading.baselines.momentum import (
    calculate_momentum_weights,
    run_momentum,
)
from rl_trading.baselines.risk_parity import (
    calculate_risk_parity_weights,
    run_risk_parity,
)


def baseline_runners():
    return {
        "buy_and_hold": lambda data: run_buy_and_hold(
            data,
            transaction_cost_rate=0.001,
            slippage_rate=0.0005,
        ),
        "equal_weight": lambda data: run_equal_weight(
            data,
            transaction_cost_rate=0.001,
            slippage_rate=0.0005,
        ),
        "momentum": lambda data: run_momentum(
            data,
            lookback=5,
            top_k=1,
            transaction_cost_rate=0.001,
            slippage_rate=0.0005,
        ),
        "mean_variance": lambda data: run_mean_variance(
            data,
            lookback=5,
            risk_aversion=5.0,
            transaction_cost_rate=0.001,
            slippage_rate=0.0005,
        ),
        "risk_parity": lambda data: run_risk_parity(
            data,
            lookback=5,
            transaction_cost_rate=0.001,
            slippage_rate=0.0005,
        ),
    }


@pytest.mark.baseline
@pytest.mark.parametrize(
    "strategy_name",
    [
        "buy_and_hold",
        "equal_weight",
        "momentum",
        "mean_variance",
        "risk_parity",
    ],
)
def test_each_baseline_returns_standard_history(
    strategy_name: str,
    baseline_market_data: pd.DataFrame,
) -> None:
    result = baseline_runners()[
        strategy_name
    ](
        baseline_market_data
    )

    expected_columns = {
        "timestamp",
        "portfolio_value",
        "cash",
        "turnover",
        "transaction_cost",
        "drawdown",
        "strategy_name",
        "benchmark_return",
        "weight_SPY",
        "weight_QQQ",
    }

    assert expected_columns.issubset(
        result.columns
    )

    assert len(result) == (
        baseline_market_data[
            "timestamp"
        ].nunique()
    )

    assert (
        result[
            "portfolio_value"
        ] > 0.0
    ).all()

    assert np.isfinite(
        result[
            "portfolio_value"
        ]
    ).all()

    assert (
        result[
            "strategy_name"
        ]
        == strategy_name
    ).all()


@pytest.mark.baseline
@pytest.mark.unit
def test_buy_and_hold_allocates_to_requested_benchmark(
    baseline_market_data: pd.DataFrame,
) -> None:
    result = run_buy_and_hold(
        baseline_market_data,
        benchmark_symbol="SPY",
    )

    invested = result.iloc[
        1:
    ]

    assert (
        invested[
            "weight_QQQ"
        ]
        == 0.0
    ).all()

    assert (
        invested[
            "weight_SPY"
        ] > 0.99
    ).all()


@pytest.mark.baseline
@pytest.mark.unit
def test_momentum_selects_stronger_trailing_asset() -> None:
    close_history = pd.DataFrame(
        {
            "SPY": [
                100.0,
                101.0,
                102.0,
                103.0,
                104.0,
                105.0,
            ],
            "QQQ": [
                100.0,
                102.0,
                104.0,
                106.0,
                108.0,
                115.0,
            ],
        }
    )

    weights = calculate_momentum_weights(
        close_history,
        lookback=5,
        top_k=1,
    )

    np.testing.assert_allclose(
        weights,
        np.array(
            [
                0.0,
                1.0,
            ]
        ),
    )


@pytest.mark.baseline
@pytest.mark.unit
def test_mean_variance_weights_are_valid_and_deterministic() -> None:
    close_history = pd.DataFrame(
        {
            "SPY": [
                100.0,
                101.0,
                101.5,
                102.0,
                103.0,
                103.5,
                104.0,
            ],
            "QQQ": [
                100.0,
                102.0,
                101.0,
                104.0,
                103.0,
                106.0,
                105.0,
            ],
        }
    )

    first = calculate_mean_variance_weights(
        close_history,
        lookback=5,
        risk_aversion=5.0,
    )

    second = calculate_mean_variance_weights(
        close_history,
        lookback=5,
        risk_aversion=5.0,
    )

    assert np.isfinite(
        first
    ).all()

    assert (
        first >= 0.0
    ).all()

    assert np.isclose(
        first.sum(),
        1.0,
    )

    np.testing.assert_allclose(
        first,
        second,
    )


@pytest.mark.baseline
@pytest.mark.unit
def test_risk_parity_favors_lower_volatility_asset() -> None:
    low_returns = np.array(
        [
            0.010,
            0.011,
            0.009,
            0.0105,
            0.0095,
            0.0102,
        ]
    )

    high_returns = np.array(
        [
            0.030,
            -0.010,
            0.025,
            -0.005,
            0.035,
            -0.015,
        ]
    )

    low_prices = 100.0 * np.cumprod(
        np.r_[
            1.0,
            1.0 + low_returns,
        ]
    )

    high_prices = 100.0 * np.cumprod(
        np.r_[
            1.0,
            1.0 + high_returns,
        ]
    )

    close_history = pd.DataFrame(
        {
            "LOW": low_prices,
            "HIGH": high_prices,
        }
    )

    weights = calculate_risk_parity_weights(
        close_history,
        lookback=6,
    )

    assert weights[0] > weights[1]

    assert np.isclose(
        weights.sum(),
        1.0,
    )


@pytest.mark.baseline
@pytest.mark.regression
@pytest.mark.parametrize(
    "strategy_name",
    [
        "buy_and_hold",
        "equal_weight",
        "momentum",
        "mean_variance",
        "risk_parity",
    ],
)
def test_future_close_change_does_not_change_past_baseline_history(
    strategy_name: str,
    baseline_market_data: pd.DataFrame,
) -> None:
    changed = baseline_market_data.copy()

    last_timestamp = changed[
        "timestamp"
    ].max()

    changed.loc[
        (
            changed["timestamp"]
            == last_timestamp
        )
        & (
            changed["symbol"]
            == "QQQ"
        ),
        "close",
    ] *= 10.0

    original_result = baseline_runners()[
        strategy_name
    ](
        baseline_market_data
    )

    changed_result = baseline_runners()[
        strategy_name
    ](
        changed
    )

    pd.testing.assert_frame_equal(
        original_result.iloc[
            :-1
        ].reset_index(
            drop=True
        ),
        changed_result.iloc[
            :-1
        ].reset_index(
            drop=True
        ),
    )


@pytest.mark.baseline
@pytest.mark.functional
def test_transaction_costs_reduce_equal_weight_terminal_value(
    baseline_market_data: pd.DataFrame,
) -> None:
    no_cost = run_equal_weight(
        baseline_market_data,
        transaction_cost_rate=0.0,
        slippage_rate=0.0,
    )

    with_cost = run_equal_weight(
        baseline_market_data,
        transaction_cost_rate=0.01,
        slippage_rate=0.0,
    )

    assert (
        with_cost[
            "portfolio_value"
        ].iloc[-1]
        <
        no_cost[
            "portfolio_value"
        ].iloc[-1]
    )


@pytest.mark.baseline
@pytest.mark.regression
def test_buy_and_hold_executes_at_next_open_not_previous_close() -> None:
    data = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2026-01-01",
                    "2026-01-02",
                ]
            ),
            "symbol": [
                "SPY",
                "SPY",
            ],
            "open": [
                100.0,
                200.0,
            ],
            "close": [
                100.0,
                200.0,
            ],
        }
    )

    result = run_buy_and_hold(
        data,
        initial_cash=100000.0,
        transaction_cost_rate=0.0,
        slippage_rate=0.0,
    )

    assert result[
        "portfolio_value"
    ].iloc[-1] == pytest.approx(
        100000.0
    ), (
        "The baseline must execute at the second day open "
        "and must not receive the already known price jump"
    )