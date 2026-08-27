from __future__ import annotations

import pytest

from rl_trading.agents.factory import (
    create_agent,
)
from rl_trading.agents.ppo_agent import (
    PPOAgent,
)
from rl_trading.agents.sac_agent import (
    SACAgent,
)
from rl_trading.agents.td3_agent import (
    TD3Agent,
)


@pytest.mark.training
@pytest.mark.parametrize(
    (
        "name",
        "expected_type",
    ),
    [
        (
            "ppo",
            PPOAgent,
        ),
        (
            "sac",
            SACAgent,
        ),
        (
            "td3",
            TD3Agent,
        ),
    ],
)
def test_agent_factory_creates_requested_type(
    name: str,
    expected_type,
) -> None:
    agent = create_agent(
        name,
        {
            "total_timesteps": 1,
        },
    )

    assert isinstance(
        agent,
        expected_type,
    )


@pytest.mark.training
@pytest.mark.negative
def test_agent_factory_rejects_unknown_algorithm() -> None:
    with pytest.raises(
        ValueError,
        match="Unknown agent",
    ):
        create_agent(
            "unknown",
            {},
        )