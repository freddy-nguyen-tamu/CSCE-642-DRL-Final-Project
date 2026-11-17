"""Causal strategy activation and run provenance.

The v8 experiment was accidentally launched with v7 environment settings.
Explicit validation makes such a run fail before touching market data.
"""
from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
from typing import Any

import numpy as np

from rl_trading.config.loader import load_yaml
from rl_trading.environments.constraints import normalize_benchmark_residual_weights
from rl_trading.utils.paths import CONFIG_DIR, PROJECT_ROOT


STRATEGY_ID = "benchmark_residual_independent_cash_v9"
STRATEGY_V11_ID = "benchmark_residual_bounded_alpha_v11"
STRATEGY_V13_ID = "benchmark_residual_risk_cash_v13"
PROVENANCE_PATHS = (
    "configs/environment.yaml",
    "configs/experiment.yaml",
    "configs/ppo.yaml",
    "src/rl_trading/environments/constraints.py",
    "src/rl_trading/environments/portfolio_env.py",
    "src/rl_trading/environments/reward.py",
    "src/rl_trading/training/callbacks.py",
    "src/rl_trading/evaluation/robust_validation.py",
    "src/rl_trading/experiment/strategy_contract.py",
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
        "benchmark_residual_active_action_scale",
        "benchmark_residual_active_action_bias",
        "benchmark_outperformance_bonus", "benchmark_outperformance_cap",
        "cash_risk_enabled", "cash_risk_vol_threshold", "cash_risk_vol_sensitivity",
        "cash_risk_max_logit_bump", "cash_allocation_mode", "relative_momentum_logit_strength",
    )
    return {
        "strategy_id": (
            STRATEGY_V13_ID
            if environment_config.get("cash_risk_enabled") is True
            and environment_config.get("benchmark_residual_enabled") is True
            and environment_config.get("benchmark_outperformance_bonus", 0.0) == 0.0
            else STRATEGY_V11_ID
            if environment_config.get("benchmark_residual_enabled")
            and environment_config.get("benchmark_residual_cash_scale") is not None
            and environment_config.get("benchmark_residual_active_action_scale") is None
            and environment_config.get("benchmark_outperformance_bonus", 0.0) > 0.0
            else STRATEGY_ID
            if environment_config.get("benchmark_residual_cash_scale") is not None
            and environment_config.get("benchmark_residual_enabled")
            else "legacy_or_unverified"
        ),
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


def verify_v11_contract(*, config_dir: Path = CONFIG_DIR) -> dict[str, Any]:
    """Verify exact v9 action geometry plus the action-dependent v11 alpha reward.

    Reject stale v10 action coordinates and missing reward code *before*
    starting the correctness gate, downloading data, or running training.
    """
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
        "benchmark_outperformance_bonus": 0.35,
        "benchmark_outperformance_cap": 0.01,
    }
    for key, expected in required.items():
        value = cfg.get(key)
        if isinstance(expected, bool):
            ok = type(value) is bool and value == expected
        else:
            ok = (isinstance(value, (float, int)) and not isinstance(value, bool)
                  and np.isfinite(value) and abs(float(value) - expected) < 1e-10)
        if not ok:
            raise RuntimeError(
                f"Incomplete v11 installation: {key} must be {expected!r}, "
                f"found {value!r}. Extract ZIP in CSCEDRL's parent directory."
            )
    for old_key in ("benchmark_residual_active_action_scale",
                    "benchmark_residual_active_action_bias", "cash_allocation_mode",
                    "benchmark_core_max_fraction", "relative_momentum_logit_strength"):
        if old_key in cfg:
            raise RuntimeError(f"Stale strategy setting (v10/v7): {old_key}")
    from rl_trading.environments.portfolio_env import PortfolioEnv
    from rl_trading.environments.reward import calculate_reward
    if ("benchmark_outperformance_bonus" not in PortfolioEnv.step.__code__.co_names
            or "benchmark_outperformance_bonus" not in PortfolioEnv.__init__.__code__.co_names):
        raise RuntimeError("Loaded PortfolioEnv does not implement the v11 alpha reward")
    neutral = normalize_benchmark_residual_weights(
        np.zeros(11), benchmark_index=7, temperature=0.6,
        active_max_fraction=0.45, advantage_threshold=1.5, gate_sharpness=4.0,
        cash_action_scale=5.0, cash_action_bias=-4.0,
    )
    if not (neutral.shape == (11,) and np.isfinite(neutral).all()
            and np.isclose(neutral.sum(), 1.0) and neutral[7] > 0.97
            and 0.015 < neutral[-1] < 0.025):
        raise RuntimeError("v11 baseline allocation contract failed")
    example = dict(previous_value=100.0, current_value=101.0, turnover=0.0,
                   drawdown=0.0, turnover_penalty=0.0, drawdown_penalty=0.0,
                   benchmark_log_return=0.0, benchmark_shortfall_penalty=0.2)
    base = calculate_reward(**example)
    extra = calculate_reward(**example,
                             benchmark_outperformance_bonus=0.35,
                             benchmark_outperformance_cap=0.01)
    if not np.isclose(extra - base, 0.35 * np.log(1.01), atol=1e-12):
        raise RuntimeError("v11 reward contract failed")
    if config_dir.resolve() == CONFIG_DIR.resolve():
        provenance = strategy_provenance(cfg)
        if provenance["strategy_id"] != STRATEGY_V11_ID:
            raise RuntimeError("v11 provenance has the wrong strategy ID")
        return provenance
    return {"strategy_id": STRATEGY_V11_ID, "environment_options": required}




def verify_v13_contract(*, config_dir: Path = CONFIG_DIR) -> dict[str, Any]:
    """Refuse stale v12 settings and ensure the real imported policy is active."""
    config = load_yaml(config_dir / "environment.yaml")
    required = {
        "benchmark_residual_enabled": True,
        "benchmark_core_fraction": 0.0,
        "benchmark_active_max_fraction": 0.45,
        "benchmark_active_advantage_threshold": 1.5,
        "benchmark_active_gate_sharpness": 4.0,
        "benchmark_max_weight": 0.995,
        "benchmark_residual_cash_scale": 8.0,
        "benchmark_residual_cash_bias": -5.7,
        "cash_risk_enabled": True,
        "cash_risk_vol_threshold": 0.025,
        "cash_risk_vol_sensitivity": 120.0,
        "cash_risk_max_logit_bump": 3.0,
        "benchmark_outperformance_bonus": 0.0,
    }
    for key, expected in required.items():
        actual = config.get(key)
        if isinstance(expected, bool):
            okay = type(actual) is bool and actual is expected
        else:
            okay = (isinstance(actual, (int, float)) and not isinstance(actual, bool)
                    and np.isfinite(actual) and abs(actual - expected) < 1e-10)
        if not okay:
            raise RuntimeError(
                f"Incomplete v13 installation: {key} must be {expected!r}, "
                f"found {actual!r}. Extract into CSCEDRL's parent directory."
            )
    for legacy in ("include_relative_spy_state", "cash_allocation_mode",
                   "benchmark_residual_active_action_scale",
                   "benchmark_core_max_fraction", "relative_momentum_logit_strength"):
        if legacy in config:
            raise RuntimeError(f"Stale strategy setting: {legacy}")

    # Reject mixed-version installs BEFORE the full pytest gate. A prior v13
    # archive contained v11 reward kwargs at call sites, while some users had
    # an older reward.py that rejected them. Verify the loaded callable's
    # public keyword interface rather than trusting configuration hashes.
    from rl_trading.environments.reward import calculate_reward
    reward_parameters = inspect.signature(calculate_reward).parameters
    required_reward_keywords = (
        "benchmark_log_return",
        "benchmark_shortfall_penalty",
        "benchmark_outperformance_bonus",
        "benchmark_outperformance_cap",
    )
    for keyword in required_reward_keywords:
        parameter = reward_parameters.get(keyword)
        if parameter is None or parameter.kind is inspect.Parameter.POSITIONAL_ONLY:
            raise RuntimeError(
                "Incomplete v13 installation: loaded calculate_reward is "
                f"missing keyword {keyword!r}. Apply the v13 gate repair ZIP."
            )

    from rl_trading.training.callbacks import ValidationSharpeCallback
    if "_last_material_score" not in ValidationSharpeCallback._on_step.__code__.co_names:
        raise RuntimeError(
            "Incomplete v13 installation: old checkpoint callback is loaded. "
            "Apply the v13 gate repair ZIP."
        )

    from rl_trading.environments.portfolio_env import PortfolioEnv
    for method, symbol in (
        (PortfolioEnv._cash_risk_logit_bump, "cash_risk_vol_threshold"),
        (PortfolioEnv._cash_risk_logit_bump, "cash_risk_vol_sensitivity"),
        (PortfolioEnv._cash_risk_logit_bump, "cash_risk_max_logit_bump"),
        (PortfolioEnv.step, "_cash_risk_logit_bump"),
        (PortfolioEnv._cash_risk_logit_bump, "_observed_market_volatility"),
    ):
        if symbol not in method.__code__.co_names:
            raise RuntimeError(f"Installed PortfolioEnv is missing v13 {symbol}")
    from rl_trading.environments.constraints import normalize_benchmark_residual_weights
    x = np.zeros(11)
    kwargs = dict(benchmark_index=7, temperature=0.6, active_max_fraction=0.45,
                  advantage_threshold=1.5, gate_sharpness=4.0,
                  cash_action_scale=8.0, cash_action_bias=-5.7)
    neutral = normalize_benchmark_residual_weights(x, **kwargs)
    defensive = normalize_benchmark_residual_weights(
        np.r_[np.zeros(10), 1.0], **kwargs)
    if not (0.003 < neutral[-1] < 0.004 and neutral[7] > 0.99
            and defensive[-1] > 0.85):
        raise RuntimeError("v13 neutral/defensive cash mapping failed")
    if config_dir.resolve() == CONFIG_DIR.resolve():
        record = strategy_provenance(config)
        if record["strategy_id"] != STRATEGY_V13_ID:
            raise RuntimeError("v13 strategy provenance mismatch")
        return record
    return {"strategy_id": STRATEGY_V13_ID, "environment_options": required}
