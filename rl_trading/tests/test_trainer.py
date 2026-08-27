from __future__ import annotations

import pytest

from rl_trading.training.trainer import (
    train_agent,
)


class FakeEnvironment:
    def __init__(
        self,
    ) -> None:
        self.seed = None

    def reset(
        self,
        seed=None,
    ):
        self.seed = seed

        return None, {}


class FakeAgent:
    def __init__(
        self,
    ) -> None:
        self.config = {
            "seed": 0,
        }
        self.environment = None

    def train(
        self,
        environment,
    ) -> None:
        self.environment = (
            environment
        )


@pytest.mark.training
@pytest.mark.unit
def test_trainer_sets_seed_and_trains_supplied_agent() -> None:
    agent = FakeAgent()
    environment = FakeEnvironment()

    returned = train_agent(
        agent,
        environment,
        seed=123,
    )

    assert returned is agent

    assert agent.config[
        "seed"
    ] == 123

    assert environment.seed == 123

    assert (
        agent.environment
        is environment
    )