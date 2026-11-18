from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd
import pytest

from rl_trading.baselines import common
from rl_trading.baselines.buy_and_hold import run_buy_and_hold
from rl_trading.baselines.equal_weight import run_equal_weight
from rl_trading.baselines.mean_variance import run_mean_variance
from rl_trading.baselines.momentum import run_momentum
from rl_trading.baselines.risk_parity import run_risk_parity


@pytest.fixture
def scoring_panel() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ("2024-12-31", "QQQ", 128.0, 132.0),
            ("2024-12-31", "SPY", 102.0, 103.02),
            ("2025-01-02", "QQQ", 103.0, 119.0),
            ("2025-01-02", "SPY", 67.0, 80.0),
            ("2025-01-03", "QQQ", 169.0, 156.0),
            ("2025-01-03", "SPY", 37.0, 49.0),
        ],
        columns=["timestamp", "symbol", "open", "close"],
    )


@pytest.fixture
def warmup_closes() -> pd.DataFrame:
    # QQQ returns 10%, then 20%. SPY returns 1%, then 2%.
    return pd.DataFrame(
        {"QQQ": [100.0, 110.0], "SPY": [100.0, 101.0]},
        index=pd.to_datetime(["2024-12-27", "2024-12-30"]),
    )


def _shares(row: pd.Series, closes: np.ndarray) -> np.ndarray:
    weights = row[["weight_QQQ", "weight_SPY"]].to_numpy(dtype=float)
    return weights * row["portfolio_value"] / closes


@pytest.mark.parametrize(
    ("runner", "uses_warmup", "target"),
    [
        (run_buy_and_hold, False, [0.0, 1.0]),
        (run_equal_weight, False, [0.5, 0.5]),
        (partial(run_momentum, lookback=2), True, [1.0, 0.0]),
        (partial(run_mean_variance, lookback=2), True, [1.0, 0.0]),
        (partial(run_risk_parity, lookback=2), True, [1 / 11, 10 / 11]),
    ],
)
def test_first_scored_trade_uses_warmup_and_next_open(
    scoring_panel, warmup_closes, runner, uses_warmup, target
) -> None:
    cash, fee_rate, slippage_rate = 1000.0, 0.001, 0.0005
    kwargs = {"warmup_closes": warmup_closes} if uses_warmup else {}
    costs = {
        "initial_cash": cash,
        "transaction_cost_rate": fee_rate,
        "slippage_rate": slippage_rate,
    }
    history = runner(scoring_panel, **costs, **kwargs)
    assert history["timestamp"].tolist() == list(
        pd.to_datetime(["2024-12-31", "2025-01-02", "2025-01-03"])
    )
    assert history.loc[0, "portfolio_value"] == cash
    assert history.loc[0, "cash"] == cash
    assert history.loc[0, "turnover"] == 0.0
    assert history.loc[0, "transaction_cost"] == 0.0

    # Starting flat, investable notional plus the proportional fee equals cash.
    notional = cash / (1.0 + fee_rate)
    marked_prices = np.array([119.0, 80.0])
    buy_prices = np.array([103.0, 67.0]) * (1.0 + slippage_rate)
    expected_shares = notional * np.array(target) / buy_prices
    first_trade = history.iloc[1]
    # The constrained optimizer can leave roundoff-level weights at the boundary.
    assert _shares(first_trade, marked_prices) == pytest.approx(expected_shares, abs=1e-10)
    assert first_trade["transaction_cost"] == pytest.approx(notional * fee_rate)
    assert first_trade["turnover"] == pytest.approx(notional / cash)
    assert first_trade["portfolio_value"] == pytest.approx(
        expected_shares @ marked_prices
    )

    changed = scoring_panel.copy()
    changed_closes = np.array([50.0, 380.0])
    changed.loc[[2, 3], "close"] = changed_closes
    changed_history = runner(changed, **costs, **kwargs)
    assert _shares(changed_history.iloc[1], changed_closes) == pytest.approx(
        _shares(first_trade, marked_prices)
    )


def test_buy_and_hold_retains_shares_and_residual_cash_through_open_gap(
    scoring_panel, monkeypatch
) -> None:
    rebalance = common.rebalance_portfolio

    def whole_share_targets(*args):
        return np.floor(rebalance(*args))

    monkeypatch.setattr(common, "rebalance_portfolio", whole_share_targets)
    history = run_buy_and_hold(
        scoring_panel,
        initial_cash=1000.0,
        transaction_cost_rate=0.001,
        slippage_rate=0.0005,
    )

    # At the second open SPY is cheap enough to buy another share with the
    # residual cash. The hold policy preserves cash and share count.
    assert history.loc[1, "cash"] > 37.0
    assert history.loc[2, "cash"] == history.loc[1, "cash"]
    assert _shares(history.iloc[1], np.array([119.0, 80.0])) == pytest.approx(
        [0.0, 14.0]
    )
    assert _shares(history.iloc[2], np.array([156.0, 49.0])) == pytest.approx(
        [0.0, 14.0]
    )
    assert history.loc[2, "turnover"] == 0.0
    assert history.loc[2, "transaction_cost"] == 0.0


def test_warmup_rejects_scoring_anchor_and_later_dates(
    scoring_panel, warmup_closes
) -> None:
    warmup_closes.index = pd.to_datetime(["2024-12-30", "2024-12-31"])
    with pytest.raises(ValueError, match="precede the scoring anchor"):
        run_momentum(scoring_panel, warmup_closes=warmup_closes)
