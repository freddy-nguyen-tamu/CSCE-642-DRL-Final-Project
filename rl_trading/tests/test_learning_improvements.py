"""Regression tests for diverse training windows and validation-based PPO stability."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rl_trading.agents.ppo_agent import LinearLearningRate
from rl_trading.config.loader import load_yaml
from rl_trading.environments.portfolio_env import PortfolioEnv
from rl_trading.experiment.profiles import (
    resolve_agent_profile,
    resolve_experiment_profile,
)
from rl_trading.training.callbacks import ValidationSharpeCallback


def _market(bars: int = 85) -> pd.DataFrame:
    days = pd.bdate_range("2021-01-04", periods=bars)
    return pd.DataFrame(
        {
            "timestamp": [day for day in days for _ in range(2)],
            "symbol": [symbol for _ in days for symbol in ("QQQ", "SPY")],
            "open": [100.0 + 0.1 * i for i in range(bars) for _ in range(2)],
            "close": [100.0 + 0.1 * i for i in range(bars) for _ in range(2)],
        }
    )


def _environment(*, window: int = 0) -> PortfolioEnv:
    return PortfolioEnv(
        _market(),
        {
            "initial_cash": 100_000,
            "benchmark_symbol": "SPY",
            "feature_columns": ["close"],
            "training_episode_bars": window,
            "rebalance_frequency": "weekly",
            "transaction_cost_rate": 0.001,
            "slippage_rate": 0.0005,
        },
    )


@pytest.mark.training
@pytest.mark.reproducibility
def test_randomized_training_windows_are_seeded_and_bounded() -> None:
    first, second = _environment(window=12), _environment(window=12)
    observation1, info1 = first.reset(seed=42)
    observation2, info2 = second.reset(seed=42)
    assert info1["timestamp"] == info2["timestamp"]
    np.testing.assert_array_equal(observation1, observation2)
    assert observation1[-3] == pytest.approx(1.0)

    action = np.zeros(first.action_space.shape, dtype=np.float32)
    for step in range(1, 13):
        observation, _, terminated, truncated, info = first.step(action)
        assert terminated == (step == 12)
        assert not truncated
        assert observation[-3] == pytest.approx(1.0 - (step % 5) / 5)
        if step in (1, 6, 11):
            assert info["rebalance_executed"]
        else:
            assert not info["rebalance_executed"]
    assert pd.Timestamp(info["timestamp"]) > pd.Timestamp(info1["timestamp"])
    with pytest.raises(RuntimeError, match="terminated"):
        first.step(action)


@pytest.mark.evaluation
def test_full_length_evaluation_not_randomized() -> None:
    env = _environment(window=0)
    _, first_info = env.reset(seed=99)
    assert pd.Timestamp(first_info["timestamp"]) == _market()["timestamp"].min()
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    n_steps = 0
    finished = False
    while not finished:
        _, _, finished, _, _ = env.step(action)
        n_steps += 1
    assert n_steps == 84


@pytest.mark.negative
@pytest.mark.parametrize("window", [-1, 1, 3.2, True])
def test_bad_training_window_rejected(window: object) -> None:
    with pytest.raises(ValueError, match="training_episode_bars"):
        _environment(window=window)


@pytest.mark.training
def test_learning_rate_anneals_and_validates() -> None:
    schedule = LinearLearningRate(1e-4, 2e-5)
    assert schedule(1.0) == pytest.approx(1e-4)
    assert schedule(0.5) == pytest.approx(6e-5)
    assert schedule(0.0) == pytest.approx(2e-5)
    assert schedule(-1.0) == pytest.approx(2e-5)
    assert schedule(2.0) == pytest.approx(1e-4)
    for initial, final in ((0, 1e-5), (1e-5, 1e-4), (float("nan"), 1e-5)):
        with pytest.raises(ValueError, match="learning rates"):
            LinearLearningRate(initial, final)


@pytest.mark.training
def test_laptop_uses_short_varied_training_research_keeps_full_budget() -> None:
    from pathlib import Path

    project = Path(__file__).resolve().parents[1]
    experiment = load_yaml(project / "configs" / "experiment.yaml")
    laptop = resolve_experiment_profile(experiment, "laptop")
    research = resolve_experiment_profile(experiment, "research")
    assert laptop["training_episode_bars"] == 252
    assert laptop["validation_early_stop"] is True
    assert laptop["validation_patience_evals"] == 5
    assert not research.get("validation_early_stop", False)
    assert research.get("training_episode_bars", 0) == 0

    ppo = load_yaml(project / "configs" / "ppo.yaml")
    laptop_ppo = resolve_agent_profile(ppo, "laptop")
    research_ppo = resolve_agent_profile(ppo, "research")
    assert laptop_ppo["learning_rate_schedule"] == "linear"
    assert laptop_ppo["n_epochs"] == 5
    assert research_ppo.get("learning_rate_schedule", "constant") == "constant"


class _DummyModel:
    def __init__(self) -> None:
        self.saved = []

    def save(self, path: str) -> None:
        self.saved.append(path)


class _Recorder:
    def __init__(self) -> None:
        self.events = []

    def record(self, kind: str, **fields) -> None:
        self.events.append((kind, fields))


@pytest.mark.training
@pytest.mark.parametrize("stop", [True, False])
def test_validation_plateau_optional_stop_preserves_best_checkpoint(
    tmp_path, monkeypatch, stop: bool
) -> None:
    import rl_trading.training.callbacks as callback_module

    values = iter((1.2, 1.1, 1.0, 0.9))
    recorder = _Recorder()
    wrapper = type("Agent", (), {"model": None})()
    callback = ValidationSharpeCallback(
        wrapper,
        lambda: object(),
        eval_freq=5,
        min_timesteps=5,
        patience_evals=2,
        min_improvement=0.01,
        output_dir=tmp_path,
        stop_on_plateau=stop,
        recorder=recorder,
    )
    callback.model = _DummyModel()
    monkeypatch.setattr(callback_module, "run_agent_backtest", lambda *a, **k: object())
    monkeypatch.setattr(
        callback_module,
        "calculate_metrics",
        lambda _: {"sharpe_ratio": next(values), "total_return": 0.1,
                   "maximum_drawdown": 0.1, "turnover": 2.0},
    )
    callback.num_timesteps = 5
    assert callback._on_step()
    callback.num_timesteps = 10
    assert callback._on_step()
    callback.num_timesteps = 15
    assert callback._on_step() == (not stop)
    assert callback.best_timestep == 5
    assert callback.stopped_on_plateau is stop
    assert len(callback.model.saved) == 1
    assert any(e[0] == "validation_plateau" and
               e[1]["training_continues"] is (not stop) for e in recorder.events)
    assert len(pd.read_csv(tmp_path / "validation_curve.csv")) == 3


@pytest.mark.training
def test_trainer_reports_plateau_stop_reason(tmp_path, monkeypatch) -> None:
    import rl_trading.training.callbacks as callback_module
    import rl_trading.training.trainer as trainer_module

    values = iter((1.0, 0.8, 0.7))
    monkeypatch.setattr(callback_module, "run_agent_backtest", lambda *a, **k: object())
    monkeypatch.setattr(
        callback_module,
        "calculate_metrics",
        lambda _: {"sharpe_ratio": next(values), "total_return": 0.1,
                   "maximum_drawdown": 0.1, "turnover": 1.0},
    )

    def train_until_callback_stops(agent, environment, seed, **kwargs):
        callback = kwargs["callback"]
        callback.model = agent.model
        for step in (5, 10, 15):
            callback.num_timesteps = step
            agent.model.num_timesteps = step
            if not callback._on_step():
                break

    monkeypatch.setattr(trainer_module, "train_agent", train_until_callback_stops)
    model = _DummyModel()
    model.num_timesteps = 0
    agent = type("Agent", (), {"model": model})()
    metadata = trainer_module.train_with_validation(
        agent,
        object(),
        lambda: object(),
        seed=7,
        max_timesteps=100,
        eval_freq=5,
        min_timesteps=5,
        patience_evals=2,
        min_improvement=0.01,
        output_dir=tmp_path,
        stop_on_plateau=True,
    )
    assert metadata["stopped_at"] == 15
    assert metadata["stop_reason"] == "validation_plateau"
    assert metadata["best_validation_timestep"] == 5
    assert metadata["validation_plateau_observed"] is True
    assert metadata["validation_evaluations"] == 3
