"""Execution and policy guardrails; no future prices, internet, or tuned returns."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rl_trading.environments.constraints import cap_risky_weights
from rl_trading.environments.portfolio_env import PortfolioEnv


def market_data(*, bars: int = 13, growth: float = 0.0) -> pd.DataFrame:
    rows = []
    for index, date in enumerate(pd.bdate_range("2024-01-02", periods=bars)):
        for symbol in ("SPY", "QQQ"):
            price = 100.0 * (1.0 + growth) ** index
            rows.append({"timestamp": date, "symbol": symbol,
                         "open": price, "close": price})
    return pd.DataFrame(rows)


def make_env(*, bars=13, growth=0.0, **kwargs) -> PortfolioEnv:
    config = {"initial_cash": 100000.0, "feature_columns": ["close"],
              "transaction_cost_rate": 0.001, "slippage_rate": 0.001,
              "max_weight": 1.0, "min_trade_weight": 0.0,
              "action_softmax_temperature": 0.1,
              "rebalance_frequency": "weekly", "benchmark_symbol": "SPY"}
    config.update(kwargs)
    return PortfolioEnv(market_data(bars=bars, growth=growth), config)


def run_actions(env: PortfolioEnv, actions: list[np.ndarray]) -> list[dict]:
    env.reset()
    results = []
    for action in actions:
        _, _, _, _, info = env.step(action)
        results.append(info)
    return results


def test_concentration_cap_preserves_proportions_and_cash():
    original = np.array([0.8, 0.1, 0.05, 0.05])
    result = cap_risky_weights(original, 0.3)
    np.testing.assert_allclose(result.sum(), 1.0)
    assert all(result[:-1] <= 0.30000001)
    assert all(result >= 0)
    assert result[-1] >= original[-1]


def test_cap_preserves_initial_cash_allocation_when_possible():
    original = np.array([0.6, 0.2, 0.1, 0.1])
    result = cap_risky_weights(original, 0.5)
    assert result[-1] == pytest.approx(0.1)
    np.testing.assert_allclose(result[:-1].sum(), 0.9)


@pytest.mark.parametrize("bad", [0.0, -0.3, 1.01, float("nan")])
def test_cap_rejects_invalid_limit(bad):
    with pytest.raises(ValueError, match="max_asset_weight"):
        cap_risky_weights(np.array([0.4, 0.4, 0.2]), bad)


def test_portfolio_applies_cap_to_actual_action():
    env = make_env(max_weight=0.25)
    env.reset()
    action = np.array([1.0, -1.0, -1.0], dtype=np.float32)
    _, _, _, _, info = env.step(action)
    assert info["target_weights"].max() <= 0.25000001
    assert info["target_cash_weight"] >= 0.5
    np.testing.assert_allclose(info["full_target_weights"].sum(), 1.0)


def test_weekly_cadence_skips_intermediate_bars():
    env = make_env()
    actions = [np.array([1.0, -1.0, -1.0], dtype=np.float32)
               if i % 2 == 0 else np.array([-1.0, 1.0, -1.0], dtype=np.float32)
               for i in range(12)]
    history = run_actions(env, actions)
    assert history[0]["rebalance_executed"]
    assert all(not row["rebalance_executed"] for row in history[1:5])
    assert all(row["turnover"] == 0.0 for row in history[1:5])
    assert all(row["slippage_cost"] == 0.0 for row in history[1:5])
    assert history[5]["rebalance_executed"]


def test_unchanged_holdings_are_not_repriced_at_slipped_prices():
    actions = [np.array([1.0, -1.0, -1.0], dtype=np.float32)] * 12
    env = make_env(min_trade_weight=0.03)
    history = run_actions(env, actions)
    first_value = history[0]["portfolio_value"]
    assert first_value < env.initial_cash
    for info in history[1:]:
        assert info["portfolio_value"] == pytest.approx(first_value, abs=1e-5)
        assert info["transaction_cost"] == 0.0
        assert info["slippage_cost"] == 0.0
        assert not info["rebalance_executed"]


def test_execution_friction_equals_cash_plus_asset_value_loss():
    env = make_env(transaction_cost_rate=0.007, slippage_rate=0.009,
                   rebalance_frequency="daily")
    env.reset()
    actions = [np.array([1.0, -1.0, -1.0], dtype=np.float32),
               np.array([-1.0, 1.0, -1.0], dtype=np.float32)]
    previous_value = env.initial_cash
    for action in actions:
        _, _, _, _, info = env.step(action)
        assert previous_value - info["portfolio_value"] == pytest.approx(
            info["transaction_cost"] + info["slippage_cost"], abs=1e-6
        )
        previous_value = info["portfolio_value"]


def test_rebalancing_less_reduces_friction_on_flat_prices():
    actions = [np.array([1.0, -1.0, -1.0], dtype=np.float32)
               if i % 2 == 0 else np.array([-1.0, 1.0, -1.0], dtype=np.float32)
               for i in range(12)]
    daily = run_actions(make_env(rebalance_frequency="daily"), actions)
    weekly = run_actions(make_env(rebalance_frequency="weekly"), actions)
    assert sum(row["turnover"] for row in weekly) < sum(row["turnover"] for row in daily)
    assert weekly[-1]["portfolio_value"] > daily[-1]["portfolio_value"]


def test_portfolio_can_grow_with_fees_on_rising_synthetic_prices():
    action = np.array([0.9, 0.9, -1.0], dtype=np.float32)
    env = make_env(bars=30, growth=0.005, max_weight=0.5,
                   min_trade_weight=0.02)
    results = run_actions(env, [action] * 29)
    assert results[-1]["portfolio_value"] > 100000.0


def test_invalid_frequency_and_trade_threshold_are_rejected():
    with pytest.raises(ValueError, match="rebalance_frequency"):
        make_env(rebalance_frequency="hourly")
    with pytest.raises(ValueError, match="min_trade_weight"):
        make_env(min_trade_weight=-0.1)


def test_rebalance_phase_is_visible_to_policy():
    env = make_env(rebalance_frequency="weekly")
    observation, _ = env.reset()
    assert observation[-3] == pytest.approx(1.0)
    action = np.array([0., 0., 0.], dtype=np.float32)
    for expected in (0.8, 0.6, 0.4, 0.2, 1.0):
        observation, *_ = env.step(action)
        assert observation[-3] == pytest.approx(expected)
    np.testing.assert_allclose(env.observation_space.high[-3:], np.ones(3))
