from __future__ import annotations

from copy import deepcopy
from typing import Any


_PROFILE_KEYS = {
    "seeds",
    "max_training_timesteps",
    "validation_eval_freq",
    "validation_min_timesteps",
    "validation_patience_evals",
    "validation_min_sharpe_improvement",
    "validation_window_months",
    "validation_min_bars_per_window",
    "telemetry_freq",
    "bootstrap_samples",
}


def resolve_experiment_profile(
    config: dict[str, Any],
    profile_name: str | None = None,
) -> dict[str, Any]:
    """Return an immutable-style merged experiment configuration."""
    if not isinstance(config, dict):
        raise TypeError("Experiment configuration must be a dictionary")

    name = str(
        profile_name
        or config.get("default_profile")
        or "laptop"
    )
    profiles = config.get("profiles", {}) or {}
    if name not in profiles:
        raise ValueError(
            f"Unknown experiment profile {name!r}; available profiles: {sorted(profiles)}"
        )

    resolved = deepcopy(config)
    profile = deepcopy(profiles[name])
    resolved.update(profile)
    resolved["profile_name"] = name

    development_only = resolved.get("development_only", False)
    if not isinstance(development_only, bool):
        raise ValueError("development_only must be a boolean")
    early_stop = resolved.get("validation_early_stop", False)
    if not isinstance(early_stop, bool):
        raise ValueError("validation_early_stop must be a boolean")
    for key in ("validation_window_months", "validation_min_bars_per_window"):
        value = resolved.get(key)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 1
        ):
            raise ValueError(f"{key} must be a positive integer")
    relative_weight = resolved.get("validation_excess_return_weight", 0.75)
    if (isinstance(relative_weight, bool) or not isinstance(relative_weight, (int, float))
            or not 0 <= float(relative_weight) < float("inf")):
        raise ValueError("validation_excess_return_weight must be finite and nonnegative")
    training_window = resolved.get("training_episode_bars", 0)
    if (isinstance(training_window, bool)
            or not isinstance(training_window, int)
            or (training_window != 0 and training_window < 2)):
        raise ValueError("training_episode_bars must be zero or at least two")

    seeds = resolved.get("seeds")
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("Experiment profile must define at least one seed")
    if len(set(int(seed) for seed in seeds)) != len(seeds):
        raise ValueError("Experiment profile seeds must be unique")

    for key in _PROFILE_KEYS.difference({"seeds", "validation_min_sharpe_improvement"}):
        if key not in resolved:
            continue
        if int(resolved[key]) <= 0:
            raise ValueError(f"{key} must be positive")

    if float(resolved.get("validation_min_sharpe_improvement", 0.0)) < 0.0:
        raise ValueError("validation_min_sharpe_improvement must be nonnegative")

    if int(resolved["validation_min_timesteps"]) > int(
        resolved["max_training_timesteps"]
    ):
        raise ValueError(
            "validation_min_timesteps must not exceed max_training_timesteps"
        )

    return resolved


def resolve_agent_profile(
    config: dict[str, Any],
    profile_name: str,
) -> dict[str, Any]:
    """Merge an algorithm's optional profile overrides into base settings."""
    if not isinstance(config, dict):
        raise TypeError("Agent configuration must be a dictionary")

    resolved = deepcopy(config)
    profiles = resolved.pop("profiles", {}) or {}
    override = deepcopy(profiles.get(profile_name, {}))
    resolved.update(override)

    policy_kwargs = resolved.get("policy_kwargs")
    if policy_kwargs is not None and not isinstance(policy_kwargs, dict):
        raise ValueError("policy_kwargs must be a dictionary")

    return resolved
