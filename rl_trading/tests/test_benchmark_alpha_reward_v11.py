"""Regress optional reward math while checking the active v13 configuration."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from rl_trading.environments.constraints import normalize_benchmark_residual_weights
from rl_trading.environments.reward import calculate_reward
from rl_trading.experiment.strategy_contract import (
    STRATEGY_V13_ID, strategy_provenance, verify_v13_contract,
)

ROOT = Path(__file__).resolve().parents[1]


def score(current, *, benchmark=0.0, bonus=0.35, cap=0.01,
          shortfall=0.2, turnover=0.0):
    return calculate_reward(
        previous_value=100.0, current_value=current,
        turnover=turnover, drawdown=0.0,
        turnover_penalty=0.002, drawdown_penalty=0.0,
        benchmark_log_return=benchmark, benchmark_shortfall_penalty=shortfall,
        benchmark_outperformance_bonus=bonus,
        benchmark_outperformance_cap=cap,
    )


def test_rolls_back_extra_actor_output_and_preserves_v9_map():
    config = yaml.safe_load((ROOT / "configs/environment.yaml").read_text())
    assert config["benchmark_residual_enabled"] is True
    assert "benchmark_residual_active_action_scale" not in config
    assert config["benchmark_active_max_fraction"] == pytest.approx(0.45)
    assert config["benchmark_active_advantage_threshold"] == pytest.approx(1.5)
    assert config["benchmark_outperformance_bonus"] == 0.0
    x = np.r_[np.zeros(10), 0.0]
    w = normalize_benchmark_residual_weights(
        x, benchmark_index=0, temperature=0.6, active_max_fraction=0.45,
        advantage_threshold=1.5, gate_sharpness=4.0,
        cash_action_scale=8.0, cash_action_bias=-5.7,
    )
    assert len(w) == len(x)
    assert w[-1] == pytest.approx(1 / (1 + math.exp(5.7)))
    assert w[0] > .99


def test_bonus_only_for_realized_net_alpha_not_same_spy_return():
    benchmark = math.log(1.01)
    assert score(101.0, benchmark=benchmark) == pytest.approx(
        score(101.0, benchmark=benchmark, bonus=0.0)
    )
    ahead = score(102.0, benchmark=benchmark)
    baseline = score(102.0, benchmark=benchmark, bonus=0.0)
    assert ahead - baseline == pytest.approx(
        0.35 * min(0.01, math.log(1.02) - benchmark)
    )
    behind = score(100.0, benchmark=benchmark)
    assert behind == pytest.approx(score(100.0, benchmark=benchmark, bonus=0.0))


def test_bonus_caps_one_day_spikes_and_includes_costs():
    benchmark = 0.0
    gain = score(112.0, benchmark=benchmark) - score(112.0, benchmark=benchmark, bonus=0.0)
    assert gain == pytest.approx(0.35 * 0.01)
    # Transaction costs are accounted for in current portfolio value, not
    # post-hoc after computing the alpha bonus.
    assert score(100.5, benchmark=0.006) == pytest.approx(
        score(100.5, benchmark=0.006, bonus=0.0)
    )
    assert score(102.0, turnover=1.0) < score(102.0)


@pytest.mark.parametrize("bonus,cap", [(-1, 0.01), (float('nan'), .01),
                                          (float('inf'), .01), (0.1, 0.0),
                                          (0.1, -0.02), (0.1, float('nan')),
                                          (0.1, 0.21)])
def test_invalid_bonus_config_rejected(bonus, cap):
    with pytest.raises(ValueError):
        score(101.0, bonus=bonus, cap=cap)


def test_reward_requires_benchmark_for_optional_alpha():
    with pytest.raises(ValueError, match="Benchmark return required"):
        calculate_reward(100, 101, 0, 0, 0, 0, benchmark_outperformance_bonus=0.5)


def test_v13_provenance_and_installation_checks():
    cfg = yaml.safe_load((ROOT / "configs/environment.yaml").read_text())
    assert verify_v13_contract()["strategy_id"] == STRATEGY_V13_ID
    assert strategy_provenance(cfg)["strategy_id"] == STRATEGY_V13_ID


def test_wrong_v10_action_config_rejected(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs/environment.yaml").read_text())
    cfg["benchmark_residual_active_action_scale"] = 5.0
    (tmp_path / "environment.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(RuntimeError, match="Stale strategy setting"):
        verify_v13_contract(config_dir=tmp_path)


def test_reward_uses_only_same_bar_realized_return():
    pytest.importorskip('gymnasium')
    import pandas as pd
    from rl_trading.environments.portfolio_env import PortfolioEnv
    def frame():
        rows = []
        for i, ts in enumerate(pd.bdate_range('2022-01-03', periods=17)):
            for symbol, g in (("QQQ", 0.003), ("SPY", 0.001)):
                px = 100.0 * ((1 + g) ** i)
                rows.append(dict(timestamp=ts, symbol=symbol, open=px, close=px))
        return pd.DataFrame(rows)
    cfg = yaml.safe_load((ROOT / 'configs/environment.yaml').read_text())
    cfg['feature_columns'] = ['close']
    a = PortfolioEnv(frame(), {**cfg, 'benchmark_outperformance_bonus': 0.35})
    b = PortfolioEnv(frame(), {**cfg, 'benchmark_outperformance_bonus': 0.0})
    assert a.action_space.shape == (3,)  # old v9 geometry
    obs_a, _ = a.reset(seed=7)
    obs_b, _ = b.reset(seed=7)
    np.testing.assert_array_equal(obs_a, obs_b)
    action = np.array([-1.0, 1.0, 0.0])
    for _ in range(5):
        _, ra, _, _, info_a = a.step(action)
        _, rb, _, _, info_b = b.step(action)
        assert info_a['portfolio_value'] == pytest.approx(info_b['portfolio_value'])
        assert ra >= rb - 1e-10


def test_future_mutation_does_not_affect_past_reward():
    pytest.importorskip('gymnasium')
    import pandas as pd
    from rl_trading.environments.portfolio_env import PortfolioEnv
    dates = pd.bdate_range('2022-01-03', periods=15)
    df = pd.DataFrame([{
        'timestamp': ts, 'symbol': sym,
        'close': 100.0 * (1 + 0.002 * (sym == 'SPY')) ** i,
        'open': 100.0 * (1 + 0.002 * (sym == 'SPY')) ** i,
    } for i, ts in enumerate(dates) for sym in ('SPY', 'QQQ')])
    mutated = df.copy()
    mutated.loc[mutated.timestamp >= dates[8], ['close', 'open']] *= 10
    cfg = yaml.safe_load((ROOT / 'configs/environment.yaml').read_text())
    cfg['feature_columns'] = ['close']
    a, b = PortfolioEnv(df, cfg), PortfolioEnv(mutated, cfg)
    a.reset(seed=7); b.reset(seed=7)
    action = np.array([0.0, 0.0, 0.0])
    for _ in range(5):
        oa, ra, *_ = a.step(action)
        ob, rb, *_ = b.step(action)
        np.testing.assert_allclose(oa, ob)
        assert ra == pytest.approx(rb)


def test_small_checkpoint_gain_is_saved_despite_plateau_tolerance(tmp_path, monkeypatch):
    """Keep the v10 checkpoint-saving bug fix after rolling back v10's actions."""
    pytest.importorskip('stable_baselines3')
    import rl_trading.training.callbacks as callbacks
    scores = iter([1.0, 1.004, 1.007, 0.999])
    monkeypatch.setattr(callbacks, 'run_agent_backtest', lambda *a, **k: object())
    monkeypatch.setattr(callbacks, 'calculate_metrics', lambda _: {
        'sharpe_ratio': next(scores), 'total_return': 0.10,
        'maximum_drawdown': 0.10, 'turnover': 1.0,
    })

    class Model:
        def __init__(self): self.saved = []
        def save(self, path): self.saved.append(path)

    callback = callbacks.ValidationSharpeCallback(
        type('Wrapper', (), {'model': None})(),
        lambda: object(), eval_freq=5, min_timesteps=5,
        patience_evals=3, min_improvement=0.01,
        output_dir=tmp_path, stop_on_plateau=True,
    )
    callback.model = Model()
    for timestep in (5, 10, 15):
        callback.num_timesteps = timestep
        assert callback._on_step()
    assert callback.best_timestep == 15
    assert len(callback.model.saved) == 3
    assert callback.no_improve_evals == 2
    callback.num_timesteps = 20
    assert callback._on_step() is False
    assert callback.best_timestep == 15
