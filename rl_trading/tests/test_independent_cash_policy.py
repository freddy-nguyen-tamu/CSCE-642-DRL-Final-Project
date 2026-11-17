"""v9 cash-allocation regression checks (replaces obsolete v7 API tests).

The independent cash decision in v9 is part of the benchmark-residual
allocation transform. The removed v7 normalize_independent_cash_weights
function is deliberately not imported or reinstated.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from rl_trading.environments.constraints import (
    normalize_benchmark_residual_weights,
    normalize_long_only_weights,
)


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "environment.yaml"


def _allocation(action, *, benchmark_index=0, cash_scale=5.0, cash_bias=-4.0):
    return normalize_benchmark_residual_weights(
        np.asarray(action, dtype=float),
        benchmark_index=benchmark_index,
        temperature=0.6,
        active_max_fraction=0.45,
        advantage_threshold=1.5,
        gate_sharpness=4.0,
        cash_action_scale=cash_scale,
        cash_action_bias=cash_bias,
    )


def test_v9_neutral_cash_is_independent_of_etf_count():
    for asset_count in (2, 3, 10, 25):
        weights = _allocation(np.zeros(asset_count + 1))
        assert weights[-1] == pytest.approx(1 / (1 + np.exp(4)))
        assert weights[0] > 0.97
        assert weights.sum() == pytest.approx(1.0)
        assert np.all(weights >= 0.0)


def test_v9_cash_is_independent_of_risky_asset_preferences():
    left = _allocation([1, -1, -1, 0])
    right = _allocation([-1, 1, -1, 0])
    assert left[-1] == pytest.approx(right[-1], abs=1e-12)
    assert left[0] > right[0]
    assert right[1] > left[1]


def test_v9_cash_decision_remains_under_policy_control():
    low = _allocation([0, 0, 0, -1])
    neutral = _allocation([0, 0, 0, 0])
    high = _allocation([0, 0, 0, 1])
    assert low[-1] < neutral[-1] < high[-1]
    assert low[-1] < 0.001
    assert high[-1] > 0.7


def test_v9_separate_cash_handles_extreme_finite_logits():
    for cash_logit in (-1e6, 1e6):
        weights = _allocation([0.2, -0.1, cash_logit])
        assert np.isfinite(weights).all()
        assert weights.sum() == pytest.approx(1.0)
        assert np.all(weights >= 0.0)


def test_v9_legacy_cash_opt_out_keeps_v8_softmax_behavior():
    actions = ([0.2, -0.1, 0.3, -0.2], [0, 0, 0, 0])
    for action in actions:
        weights = _allocation(action, benchmark_index=1, cash_scale=None)
        baseline = normalize_long_only_weights(np.asarray(action, dtype=float), 0.6)
        assert weights[-1] == pytest.approx(baseline[-1])


@pytest.mark.parametrize("scale,bias", [
    (0.0, -4.0), (-1.0, -4.0), (float("nan"), -4.0),
    (float("inf"), -4.0), (5.0, float("nan")),
    (5.0, float("inf")), (True, -4.0), (5.0, True),
])
def test_v9_invalid_cash_parameters_are_rejected(scale, bias):
    with pytest.raises(ValueError):
        _allocation([0, 0, 0], cash_scale=scale, cash_bias=bias)


def test_v13_environment_config_uses_residual_cash_not_v7_cash_mode():
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["benchmark_residual_enabled"] is True
    assert cfg["benchmark_core_fraction"] == 0.0
    assert cfg["benchmark_residual_cash_scale"] == pytest.approx(8.0)
    assert cfg["benchmark_residual_cash_bias"] == pytest.approx(-5.7)
    assert "cash_allocation_mode" not in cfg
    assert "benchmark_core_max_fraction" not in cfg
