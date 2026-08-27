from __future__ import annotations

from typing import Any

from rl_trading.utils.reproducibility import (
    set_seed,
)


def train_agent(
    agent: Any,
    environment: Any,
    seed: int,
) -> Any:
    """Train one agent and keep the seed explicit."""
    set_seed(
        seed
    )

    if hasattr(
        agent,
        "config",
    ):
        agent.config = dict(
            agent.config
        )
        agent.config[
            "seed"
        ] = seed

    environment.reset(
        seed=seed
    )

    agent.train(
        environment
    )

    return agent