from __future__ import annotations

from pathlib import Path

from rl_trading.config.loader import load_yaml
from rl_trading.experiment.profiles import (
    resolve_agent_profile,
    resolve_experiment_profile,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_laptop_profile_is_default_and_materially_lighter() -> None:
    config = load_yaml(PROJECT_ROOT / "configs" / "experiment.yaml")
    laptop = resolve_experiment_profile(config)
    research = resolve_experiment_profile(config, "research")

    assert laptop["profile_name"] == "laptop"
    assert laptop["seeds"] == [7, 42, 100]
    assert laptop["max_training_timesteps"] == 120000
    assert laptop["validation_min_timesteps"] == 30000
    assert laptop["cpu_threads"] == 4
    assert laptop["telemetry_freq"] == 250
    assert research["telemetry_freq"] == 1000
    assert len(laptop["seeds"]) < len(research["seeds"])
    assert laptop["max_training_timesteps"] < research["max_training_timesteps"]


def test_agent_profile_uses_small_network_on_laptop() -> None:
    config = load_yaml(PROJECT_ROOT / "configs" / "ppo.yaml")
    laptop = resolve_agent_profile(config, "laptop")
    research = resolve_agent_profile(config, "research")

    assert laptop["policy_kwargs"]["net_arch"] == [64, 64]
    assert laptop["device"] == "cpu"
    assert research["policy_kwargs"]["net_arch"] == [256, 256]
