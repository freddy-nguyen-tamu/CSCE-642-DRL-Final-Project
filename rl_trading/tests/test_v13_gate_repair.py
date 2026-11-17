"""Guard against mixed-version reward and checkpoint installations."""
from __future__ import annotations

import inspect

import pytest

from rl_trading.environments.reward import calculate_reward
from rl_trading.experiment.strategy_contract import verify_v13_contract


def test_reward_accepts_environment_keywords_without_activating_alpha_bonus():
    params = inspect.signature(calculate_reward).parameters
    assert {"benchmark_log_return", "benchmark_shortfall_penalty",
            "benchmark_outperformance_bonus", "benchmark_outperformance_cap"} <= set(params)
    arguments = dict(previous_value=100.0, current_value=101.0,
                     turnover=0.01, drawdown=0.02, turnover_penalty=0.002,
                     drawdown_penalty=0.001, benchmark_log_return=0.005,
                     benchmark_shortfall_penalty=0.2)
    expected = calculate_reward(**arguments)
    actual = calculate_reward(**arguments, benchmark_outperformance_bonus=0.0,
                              benchmark_outperformance_cap=0.01)
    assert actual == pytest.approx(expected)


def test_verified_startup_rejects_stale_reward_api(monkeypatch):
    import rl_trading.environments.reward as reward_module

    def outdated_reward(previous_value, current_value, turnover, drawdown,
                        turnover_penalty, drawdown_penalty):
        return 0.0

    monkeypatch.setattr(reward_module, "calculate_reward", outdated_reward)
    with pytest.raises(RuntimeError, match="missing keyword"):
        verify_v13_contract()


def test_verified_startup_rejects_stale_checkpoint_callback(monkeypatch):
    from rl_trading.training.callbacks import ValidationSharpeCallback
    monkeypatch.setattr(ValidationSharpeCallback, "_on_step", lambda self: True)
    with pytest.raises(RuntimeError, match="old checkpoint callback"):
        verify_v13_contract()


def test_verified_v13_integrated_interfaces():
    assert verify_v13_contract()["strategy_id"] == "benchmark_residual_risk_cash_v13"
