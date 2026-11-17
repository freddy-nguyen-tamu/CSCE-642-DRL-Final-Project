"""v13 regression tests for risk-conditioned independent cash and causal state."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from rl_trading.environments.constraints import normalize_benchmark_residual_weights
from rl_trading.environments.portfolio_env import PortfolioEnv
from rl_trading.experiment.strategy_contract import (
    STRATEGY_V13_ID, strategy_provenance, verify_v13_contract,
)
from rl_trading.evaluation.robust_validation import score_validation_windows

ROOT = Path(__file__).resolve().parents[1]


def cfg(**overrides):
    options = yaml.safe_load((ROOT / 'configs/environment.yaml').read_text())
    options['feature_columns'] = ['close']
    options.update(overrides)
    return options


def panel(*, n=45, grow=0.003, shock=False):
    prices = [100.0]
    for i in range(1, n):
        change = grow if not shock else (.07 if i % 2 else -.06)
        prices.append(prices[-1] * (1.0 + change))
    return pd.DataFrame([
        {'timestamp': date, 'symbol': sym, 'close': price,
         'open': price}
        for date, price in zip(pd.bdate_range('2022-01-03', periods=n), prices)
        for sym in ('SPY', 'QQQ')
    ])


def make_env(**options):
    return PortfolioEnv(panel(**{k: options.pop(k) for k in tuple(options)
                                 if k in ('n', 'grow', 'shock')}), cfg(**options))


def test_verified_v13_contract_and_source_fingerprint():
    result = verify_v13_contract()
    assert result['strategy_id'] == STRATEGY_V13_ID
    assert strategy_provenance(cfg())['strategy_id'] == STRATEGY_V13_ID
    assert result['source_sha256']
    assert all(len(x) == 64 for x in result['source_sha256'].values())


@pytest.mark.parametrize('key,bad', [
    ('cash_risk_enabled', False),
    ('cash_risk_vol_threshold', 0.5),
    ('cash_risk_vol_sensitivity', 0),
    ('cash_risk_max_logit_bump', -1),
    ('benchmark_active_max_fraction', .12),
    ('benchmark_residual_cash_scale', 5.0),
    ('benchmark_residual_cash_bias', -4.0),
    ('benchmark_max_weight', .99),
])
def test_v12_or_invalid_settings_rejected(key, bad, tmp_path):
    options = cfg(**{key: bad})
    (tmp_path / 'environment.yaml').write_text(yaml.safe_dump(options))
    with pytest.raises(RuntimeError, match='Incomplete v13 installation'):
        verify_v13_contract(config_dir=tmp_path)


def test_v12_additional_state_is_removed_and_action_space_is_v9_compatible():
    env = make_env()
    expected_features = len(env.symbols) * len(env.feature_columns)
    expected = expected_features + len(env.symbols) + 2 + 3
    assert env.observation_space.shape == (expected,)
    assert env.action_space.shape == (len(env.symbols) + 1,)
    obs, _ = env.reset(seed=42)
    assert len(obs) == expected
    assert np.all(np.isfinite(obs))


def test_neutral_cash_reduces_rising_market_idle_cash_vs_v9():
    a = normalize_benchmark_residual_weights(
        np.zeros(3), benchmark_index=1, temperature=.6,
        cash_action_scale=8, cash_action_bias=-5.7,
        active_max_fraction=.45, advantage_threshold=1.5, gate_sharpness=4)
    b = normalize_benchmark_residual_weights(
        np.zeros(3), benchmark_index=1, temperature=.6,
        cash_action_scale=5, cash_action_bias=-4,
        active_max_fraction=.45, advantage_threshold=1.5, gate_sharpness=4)
    assert .003 < a[-1] < .004
    assert a[-1] < b[-1]
    assert a[1] > b[1]
    env = make_env()
    env.reset(seed=1)
    _, _, _, _, info = env.step(np.zeros(3))
    assert info['full_target_weights'][env._benchmark_index] == pytest.approx(.995)
    assert info['target_cash_weight'] >= .0035
    assert info['cash_risk_logit_bump'] == 0.0


def test_actor_retains_ability_to_defend_and_choose_active_etfs():
    env = make_env()
    env.reset(seed=5)
    _, _, _, _, info = env.step(np.array([0.0, 0.0, 1.0]))
    assert info['target_cash_weight'] > .85
    assert info['full_target_weights'].sum() == pytest.approx(1.0)
    env.reset(seed=5)
    _, _, _, _, active = env.step(np.array([1.0, -1.0, -1.0]))
    assert active['active_risky_fraction'] > .20
    assert active['target_cash_weight'] >= 0.0


def test_volatility_cash_overlay_uses_only_prior_closes():
    df = panel(n=45, shock=True)
    cfg1 = cfg()
    env = PortfolioEnv(df, cfg1)
    env.reset(seed=8)
    # No long history means no future-volatility leakage at start.
    assert env._observed_market_volatility() == 0.0
    assert env._cash_risk_logit_bump() == 0.0
    action = np.zeros(3)
    record = []
    for _ in range(25):
        _, _, _, _, info = env.step(action)
        record.append(info['cash_risk_logit_bump'])
    assert max(record[3:]) > 0.0
    assert max(record) <= cfg1['cash_risk_max_logit_bump']
    assert env._observed_market_volatility() > cfg1['cash_risk_vol_threshold']
    assert env._cash_risk_logit_bump() > 0

    # Mutating *future* prices cannot affect any past risk/cash decisions.
    mutated = df.copy()
    boundary = sorted(df.timestamp.unique())[20]
    mutated.loc[mutated.timestamp >= boundary, ['open', 'close']] *= 20
    original = PortfolioEnv(df, cfg1)
    future = PortfolioEnv(mutated, cfg1)
    original.reset(seed=8); future.reset(seed=8)
    for _ in range(18):
        obs1, r1, _, _, i1 = original.step(action)
        obs2, r2, _, _, i2 = future.step(action)
        np.testing.assert_allclose(obs1, obs2)
        assert r1 == pytest.approx(r2)
        assert i1['cash_risk_logit_bump'] == pytest.approx(i2['cash_risk_logit_bump'])


def test_cash_risk_offset_is_zero_when_disabled_even_in_volatile_market():
    env = PortfolioEnv(panel(shock=True), cfg(cash_risk_enabled=False))
    env.reset(seed=7)
    for _ in range(30):
        _, _, _, _, info = env.step(np.zeros(3))
        assert info['cash_risk_logit_bump'] == 0.0


@pytest.mark.parametrize('key,bad', [
    ('cash_risk_enabled', 1),
    ('cash_risk_vol_threshold', -1),
    ('cash_risk_vol_threshold', float('nan')),
    ('cash_risk_vol_sensitivity', 0),
    ('cash_risk_vol_sensitivity', True),
    ('cash_risk_max_logit_bump', float('inf')),
])
def test_invalid_cash_risk_configuration_rejected(key, bad):
    with pytest.raises(ValueError, match=key):
        make_env(**{key: bad})


def test_validation_selection_more_sensitively_rewards_net_excess_returns():
    def m(sharpe, ret):
        return {'sharpe_ratio': sharpe, 'total_return': ret,
                'maximum_drawdown': .08, 'turnover': 1.0}
    spy = [.15, .15]
    safe = [m(1.50, .155), m(1.50, .155)]
    worse = [m(1.515, .149), m(1.515, .149)]
    score_safe = score_validation_windows(safe, spy, excess_return_weight=18.0)
    score_worse = score_validation_windows(worse, spy, excess_return_weight=18.0)
    assert score_safe['validation_score'] > score_worse['validation_score']
    assert score_safe['mean_excess_return_vs_spy'] > 0
    assert score_worse['mean_excess_return_vs_spy'] < 0
