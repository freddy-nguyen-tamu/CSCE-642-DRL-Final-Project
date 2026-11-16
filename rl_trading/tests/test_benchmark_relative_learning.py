"""Ablations and causal regression tests for benchmark-aware DRL iteration 4."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from rl_trading.config.loader import load_yaml
from rl_trading.environments.portfolio_env import PortfolioEnv
from rl_trading.environments.reward import calculate_reward
from rl_trading.evaluation.robust_validation import score_validation_windows
from rl_trading.experiment.profiles import resolve_experiment_profile


def market(*, spy_daily: float = 0.01, bars: int = 26) -> pd.DataFrame:
    rows = []
    for i, day in enumerate(pd.bdate_range("2021-02-01", periods=bars)):
        # Open and close coincide, avoiding artificial overnight gain assumptions.
        for symbol, price in (("SPY", 100 * (1 + spy_daily) ** i), ("QQQ", 100.0)):
            rows.append({"timestamp": day, "symbol": symbol, "open": price, "close": price})
    return pd.DataFrame(rows)


def environment(*, spy_daily: float = 0.01, **options) -> PortfolioEnv:
    config = {
        "feature_columns": ["close"], "benchmark_symbol": "SPY",
        "initial_cash": 100000.0, "transaction_cost_rate": 0.001,
        "slippage_rate": 0.0005, "rebalance_frequency": "weekly",
        "min_trade_weight": 0.03, "max_weight": 0.5,
        "benchmark_core_fraction": 0.35,
        "benchmark_shortfall_penalty": 0.2,
    }
    config.update(options)
    return PortfolioEnv(market(spy_daily=spy_daily), config)


def test_core_uses_only_risky_budget_and_leaves_cash_unchanged():
    env = environment(benchmark_core_fraction=0.4)
    env.reset(seed=7)
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    _, _, _, _, info = env.step(action)
    # For 2 assets and cash, neutral softmax means 1/3 per entry.
    # 40% of the 2/3 invested sleeve belongs in SPY; 60% remains active.
    np.testing.assert_allclose(info["target_cash_weight"], 1 / 3, atol=1e-8)
    assert info["full_target_weights"][env._benchmark_index] == pytest.approx(
        (1 / 3) * .6 + (2 / 3) * .4
    )
    assert np.isfinite(info["active_log_return"])
    assert info["full_target_weights"].sum() == pytest.approx(1.0)
    assert max(info["full_target_weights"][:-1]) <= 0.5


def test_core_improves_flat_tilt_in_a_rising_spy_scenario_after_fees():
    action = np.zeros(3, dtype=np.float32)
    values = []
    for core in (0.0, .35):
        env = environment(benchmark_core_fraction=core)
        env.reset(seed=3)
        for _ in range(len(env.timestamps)-1):
            _, _, done, truncated, info = env.step(action)
        assert done and not truncated
        values.append(info["portfolio_value"])
    assert values[1] > values[0] > 100000.0


def test_core_not_a_guarantee_in_down_markets():
    action = np.zeros(3, dtype=np.float32)
    values = []
    for core in (0., .35):
        env = environment(spy_daily=-.01, benchmark_core_fraction=core)
        env.reset(seed=3)
        for _ in range(len(env.timestamps) - 1):
            _, _, _, _, info = env.step(action)
        values.append(info["portfolio_value"])
    assert values[1] < values[0]


def test_benchmark_reward_incentive_is_action_dependent():
    kw = {"previous_value": 100., "current_value": 101., "turnover": 0.,
          "drawdown": 0., "turnover_penalty": 0., "drawdown_penalty": 0.}
    without = calculate_reward(**kw)
    matched = calculate_reward(**kw, benchmark_log_return=0.005,
                               benchmark_shortfall_penalty=.5)
    behind = calculate_reward(**kw, benchmark_log_return=0.02,
                              benchmark_shortfall_penalty=.5)
    assert matched == pytest.approx(without)
    assert behind < matched
    # If the policy outperforms SPY there is no extra penalty.
    ahead = calculate_reward(**kw, benchmark_log_return=-0.04,
                            benchmark_shortfall_penalty=.5)
    assert ahead == pytest.approx(without)


@pytest.mark.parametrize("bad", [-1., float('nan'), float('inf')])
def test_invalid_reward_penalty_rejected(bad):
    with pytest.raises(ValueError):
        calculate_reward(100., 101., 0., 0., 0., 0.,
                         benchmark_log_return=.01, benchmark_shortfall_penalty=bad)


def test_benchmark_is_required_when_its_penalty_is_enabled():
    with pytest.raises(ValueError, match="Benchmark return required"):
        calculate_reward(100., 101., 0., 0., 0., 0., benchmark_shortfall_penalty=.1)


@pytest.mark.parametrize('field,bad', [
    ('benchmark_core_fraction', -0.1),
    ('benchmark_core_fraction', 1.001),
    ('benchmark_core_fraction', math.nan),
    ('benchmark_shortfall_penalty', -0.2),
    ('benchmark_shortfall_penalty', math.inf),
])
def test_invalid_core_or_shortfall_is_rejected(field, bad):
    with pytest.raises(ValueError, match=field):
        environment(**{field: bad})


def _fold(sharpe: float, gain: float) -> dict:
    return {'sharpe_ratio': sharpe, 'total_return': gain,
            'maximum_drawdown': .10, 'turnover': 1.0}


def test_robust_selection_prioritizes_excess_return_when_configured():
    # Sharpe-only favours A; a benchmark-aware objective favours B, whose
    # net returns are actually above SPY in both periods.
    low_beta = [_fold(1.6, .07), _fold(1.6, .07)]
    beats_spy = [_fold(1.4, .13), _fold(1.4, .13)]
    benchmark = [.12, .12]
    old_a = score_validation_windows(low_beta, benchmark)
    old_b = score_validation_windows(beats_spy, benchmark)
    new_a = score_validation_windows(low_beta, benchmark, excess_return_weight=6.)
    new_b = score_validation_windows(beats_spy, benchmark, excess_return_weight=6.)
    assert old_a['validation_score'] > old_b['validation_score']
    assert new_b['validation_score'] > new_a['validation_score']
    assert new_a['beat_spy_window_fraction'] == 0.0
    assert new_b['beat_spy_window_fraction'] == 1.0
    assert new_b['worst_excess_return_vs_spy'] == pytest.approx(.01)


@pytest.mark.parametrize('bad', [-1., float('nan'), float('inf'), True])
def test_invalid_scoring_weight_rejected(bad):
    with pytest.raises(ValueError, match='excess_return_weight'):
        score_validation_windows([_fold(1., .1), _fold(1., .1)], [.02, .02],
                                 excess_return_weight=bad)


def test_quick_profile_is_configured_for_excess_return_and_not_final_test():
    from pathlib import Path
    config_path = Path(__file__).parents[1] / 'configs' / 'experiment.yaml'
    quick = resolve_experiment_profile(load_yaml(config_path), 'quick')
    assert quick['development_only'] is True
    assert quick['validation_excess_return_weight'] >= 4.0
    assert quick['agents'] == ['ppo']


def test_benchmark_reward_uses_next_close_only_not_future_path():
    original = market(bars=12)
    changed = original.copy()
    changed.loc[changed.timestamp >= original.timestamp.unique()[4], 'close'] *= 2
    settings = {
        'feature_columns': ['close'], 'benchmark_symbol': 'SPY',
        'benchmark_core_fraction': .35, 'benchmark_shortfall_penalty': .2,
        'rebalance_frequency': 'weekly', 'max_weight': .50
    }
    a, b = PortfolioEnv(original, settings), PortfolioEnv(changed, settings)
    a.reset(seed=9)
    b.reset(seed=9)
    action = np.zeros(3, dtype=np.float32)
    for _ in range(2):
        obs_a, r_a, *_ = a.step(action)
        obs_b, r_b, *_ = b.step(action)
        np.testing.assert_allclose(obs_a, obs_b)
        assert r_a == pytest.approx(r_b)
