"""Causal strategy activation and run provenance.

The v8 experiment was accidentally launched with v7 environment settings.
Explicit validation makes such a run fail before touching market data.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from rl_trading.config.loader import load_yaml
from rl_trading.environments.constraints import normalize_benchmark_residual_weights
from rl_trading.utils.paths import CONFIG_DIR, PROJECT_ROOT


STRATEGY_ID = "benchmark_residual_independent_cash_v9"
PROVENANCE_PATHS = (
    "configs/environment.yaml",
    "configs/experiment.yaml",
    "configs/ppo.yaml",
    "src/rl_trading/environments/constraints.py",
    "src/rl_trading/environments/portfolio_env.py",
    "src/rl_trading/environments/reward.py",
    "src/rl_trading/training/callbacks.py",
    "src/rl_trading/evaluation/robust_validation.py",
)


def strategy_provenance(
    environment_config: dict[str, Any],
    *,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Fingerprint the actual code/config used, without credentials or data."""
    hashes = {}
    for relative in PROVENANCE_PATHS:
        path = project_root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Missing strategy source: {path}")
        hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    keys = (
        "benchmark_residual_enabled", "benchmark_core_fraction",
        "benchmark_max_weight", "benchmark_active_max_fraction",
        "benchmark_active_advantage_threshold", "benchmark_active_gate_sharpness",
        "benchmark_residual_cash_scale", "benchmark_residual_cash_bias",
        "cash_allocation_mode", "relative_momentum_logit_strength",
    )
    return {
        "strategy_id": STRATEGY_ID if environment_config.get("benchmark_residual_cash_scale") is not None
                       and environment_config.get("benchmark_residual_enabled") else "legacy_or_unverified",
        "environment_options": {
            name: environment_config[name] for name in keys if name in environment_config
        },
        "source_sha256": hashes,
    }


def verify_v9_contract(*, config_dir: Path = CONFIG_DIR) -> dict[str, Any]:
    """Refuse stale v7/v8 settings or missing implementation before training."""
    cfg = load_yaml(config_dir / "environment.yaml")
    required = {
        "benchmark_residual_enabled": True,
        "benchmark_core_fraction": 0.0,
        "benchmark_active_max_fraction": 0.45,
        "benchmark_active_advantage_threshold": 1.5,
        "benchmark_active_gate_sharpness": 4.0,
        "benchmark_max_weight": 0.99,
        "benchmark_residual_cash_scale": 5.0,
        "benchmark_residual_cash_bias": -4.0,
    }
    for name, expected in required.items():
        actual = cfg.get(name)
        if isinstance(expected, bool):
            matches = type(actual) is bool and actual is expected
        else:
            matches = (isinstance(actual, (int, float)) and not isinstance(actual, bool)
                       and np.isfinite(actual) and abs(actual - expected) < 1e-10)
        if not matches:
            raise RuntimeError(
                f"Incomplete v9 installation: {name} must be {expected!r}, "
                f"but environment.yaml contains {actual!r}. "
                "Extract the ZIP into the PARENT directory containing CSCEDRL."
            )
    for old in ("cash_allocation_mode", "benchmark_core_max_fraction",
                "relative_momentum_logit_strength"):
        if old in cfg:
            raise RuntimeError(f"Stale strategy setting is still active: {old}")

    # Also check the environment that training actually imports. Previously,
    # the config snapshot silently kept v7 settings even for a v8-named run.
    from rl_trading.environments.portfolio_env import PortfolioEnv
    if ("benchmark_residual_cash_scale" not in PortfolioEnv.step.__code__.co_names
            or "benchmark_residual_cash_scale" not in PortfolioEnv.__init__.__code__.co_names):
        raise RuntimeError(
            "Incomplete v9 installation: loaded PortfolioEnv does not support "
            "the verified residual cash allocation"
        )

    # Exercise the actual implementation, not just an asserted config string.
    neutral = normalize_benchmark_residual_weights(
        np.zeros(11), benchmark_index=7, temperature=0.6,
        active_max_fraction=0.45, advantage_threshold=1.5,
        gate_sharpness=4.0, cash_action_scale=5.0, cash_action_bias=-4.0,
    )
    defensive = normalize_benchmark_residual_weights(
        np.r_[np.zeros(10), 1.0], benchmark_index=7, temperature=0.6,
        cash_action_scale=5.0, cash_action_bias=-4.0,
    )
    if not (np.isfinite(neutral).all() and np.isclose(neutral.sum(), 1.0)
            and 0.015 < neutral[-1] < 0.025
            and neutral[7] > 0.97
            and defensive[-1] > 0.70):
        raise RuntimeError("Incomplete v9 installation: residual cash/benchmark mapping failed")
    if config_dir.resolve() == CONFIG_DIR.resolve():
        return strategy_provenance(cfg)
    return {"strategy_id": STRATEGY_ID, "environment_options": required}
