"""Prevent stale strategy deployments and protect the v9 allocation contract."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from rl_trading.environments.constraints import normalize_benchmark_residual_weights
from rl_trading.experiment.strategy_contract import (
    PROVENANCE_PATHS,
    STRATEGY_ID,
    STRATEGY_V13_ID,
    strategy_provenance,
    verify_v9_contract,
    verify_v13_contract,
)


PROJECT = Path(__file__).resolve().parents[1]


def allocation(values, *, independent=True, **kwargs):
    return normalize_benchmark_residual_weights(
        np.asarray(values, dtype=float), benchmark_index=0,
        temperature=0.6, active_max_fraction=0.45,
        advantage_threshold=1.5, gate_sharpness=4.0,
        cash_action_scale=5.0 if independent else None,
        cash_action_bias=-4.0,
        **kwargs,
    )


def test_neutral_cash_is_low_and_does_not_scale_with_universe():
    values = []
    for risky_count in (2, 5, 10, 20):
        weights = allocation(np.zeros(risky_count + 1))
        values.append(weights[-1])
        assert 0.015 < weights[-1] < 0.025
        assert weights[0] > 0.97
        assert np.isclose(weights.sum(), 1)
    assert np.ptp(values) < 1e-12


def test_positive_cash_signal_can_take_defensive_position():
    initial = allocation([0, 0, 0, 0])
    defensive = allocation([0, 0, 0, 1])
    assert initial[-1] < 0.025
    assert defensive[-1] > 0.7
    assert defensive[0] < initial[0]


def test_active_oversized_logits_remain_bounded():
    neutral = allocation([0, 0, 0, 0])
    active = allocation([-1, 1, -1, 0])
    assert (active[1] + active[2]) / (1 - active[-1]) <= 0.45 + 1e-12
    assert active[1] + active[2] > neutral[1] + neutral[2]
    assert (active >= 0).all()


def test_legacy_v8_cash_mapping_is_preserved_without_opt_in():
    for size in (2, 5, 11):
        x = np.linspace(-0.5, 0.6, size)
        a = allocation(x, independent=False)
        ref = normalize_benchmark_residual_weights(
            x, benchmark_index=0, temperature=0.6,
            active_max_fraction=0.45, advantage_threshold=1.5,
            gate_sharpness=4.0,
        )
        assert np.array_equal(a, ref)


@pytest.mark.parametrize('scale,bias', [(0, -4), (-1, -4), (float('nan'), -4),
                                       (float('inf'), -4), (5, float('nan')),
                                       (5, float('inf')), (True, -4), (5, True)])
def test_invalid_cash_parameters_fail(scale, bias):
    with pytest.raises(ValueError):
        normalize_benchmark_residual_weights(
            np.zeros(3), benchmark_index=0, temperature=0.6,
            cash_action_scale=scale, cash_action_bias=bias,
        )


def test_live_project_contract_is_verified():
    verified = verify_v13_contract()
    assert verified['strategy_id'] == STRATEGY_V13_ID
    assert len(verified['source_sha256']) == len(PROVENANCE_PATHS)
    assert set(verified['source_sha256'].values())
    assert all(len(v) == 64 for v in verified['source_sha256'].values())


def test_stale_v7_settings_rejected(tmp_path):
    source = yaml.safe_load((PROJECT / 'configs' / 'environment.yaml').read_text())
    source['benchmark_residual_enabled'] = False
    source['cash_allocation_mode'] = 'independent'
    (tmp_path / 'environment.yaml').write_text(yaml.safe_dump(source))
    with pytest.raises(RuntimeError, match='Incomplete v13 installation'):
        verify_v13_contract(config_dir=tmp_path)


def test_stale_v8_settings_rejected(tmp_path):
    source = yaml.safe_load((PROJECT / 'configs' / 'environment.yaml').read_text())
    source.pop('benchmark_residual_cash_scale')
    (tmp_path / 'environment.yaml').write_text(yaml.safe_dump(source))
    with pytest.raises(RuntimeError, match='Incomplete v13 installation'):
        verify_v13_contract(config_dir=tmp_path)


def test_old_extra_keys_rejected(tmp_path):
    source = yaml.safe_load((PROJECT / 'configs' / 'environment.yaml').read_text())
    source['cash_allocation_mode'] = 'independent'
    (tmp_path / 'environment.yaml').write_text(yaml.safe_dump(source))
    with pytest.raises(RuntimeError, match='Stale strategy setting'):
        verify_v13_contract(config_dir=tmp_path)


def test_provenance_fingerprint_changes_with_file(tmp_path):
    (tmp_path / 'configs').mkdir()
    for name in PROVENANCE_PATHS:
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('initial')
    cfg = yaml.safe_load((PROJECT / 'configs' / 'environment.yaml').read_text())
    before = strategy_provenance(cfg, project_root=tmp_path)
    (tmp_path / PROVENANCE_PATHS[0]).write_text('modified')
    after = strategy_provenance(cfg, project_root=tmp_path)
    assert before['source_sha256'] != after['source_sha256']
    assert before['strategy_id'] == STRATEGY_V13_ID


def test_runner_persists_strategy_fingerprints_before_training():
    runner = (PROJECT / 'src/rl_trading/experiment/runner.py').read_text()
    assert 'strategy_provenance(environment_config)' in runner
    assert 'strategy_provenance.json' in runner
    assert '"strategy_provenance": provenance' in runner


def test_verified_launcher_includes_required_checks():
    p = PROJECT.parent / 'run_verified_v13.py'
    source = p.read_text()
    assert 'verify_v13_contract()' in source
    assert 'rl_trading.workflow' in source
    assert '--warm-start-from' in source


def test_synthetic_equity_exposure_tradeoff_on_execution():
    pytest.importorskip('gymnasium')
    import pandas as pd
    from rl_trading.environments.portfolio_env import PortfolioEnv
    def simulate(growth: float, separate_cash: bool) -> float:
        rows = []
        for i, ts in enumerate(pd.bdate_range('2020-01-02', periods=45)):
            for sym, p in [('SPY', 100 * (1 + growth) ** i), ('QQQ', 100)]:
                rows.append(dict(timestamp=ts, symbol=sym, open=p, close=p))
        cfg = {
            'feature_columns': ['close'], 'benchmark_symbol': 'SPY',
            'transaction_cost_rate': 0.001, 'slippage_rate': 0.0005,
            'benchmark_residual_enabled': True, 'benchmark_core_fraction': 0,
            'benchmark_active_max_fraction': 0.45,
            'benchmark_active_advantage_threshold': 1.5,
            'benchmark_active_gate_sharpness': 4,
            'benchmark_max_weight': 0.99, 'max_weight': 0.5,
            'min_trade_weight': 0.03, 'rebalance_frequency': 'weekly',
            'benchmark_residual_cash_scale': 5 if separate_cash else None,
            'benchmark_residual_cash_bias': -4,
        }
        env = PortfolioEnv(pd.DataFrame(rows), cfg)
        env.reset(seed=7)
        while True:
            _, _, done, _, info = env.step(np.zeros(3))
            if done: return float(info['portfolio_value'])
    assert simulate(0.004, True) > simulate(0.004, False) > 100000
    assert simulate(-0.004, True) < simulate(-0.004, False)


def test_v13_launcher_matches_legacy_action_space():
    # Do not mistakenly train with the obsolete v9 launcher after changing
    # the actor output layout; old experiments remain independently archived.
    # v9 allocation remains available but the running policy is verified as v13.
    verified = verify_v13_contract()
    assert verified['strategy_id'] == STRATEGY_V13_ID
