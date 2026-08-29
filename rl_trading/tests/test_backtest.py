from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rl_trading.environments.portfolio_env import (
    PortfolioEnv,
)
from rl_trading.evaluation.backtest import (
    run_agent_backtest,
)


class ZeroAgent:
    def __init__(
        self,
        action_size: int,
    ) -> None:
        self.action_size = action_size
        self.calls = 0

    def predict(
        self,
        observation,
    ) -> np.ndarray:
        self.calls += 1

        return np.zeros(
            self.action_size,
            dtype=np.float32,
        )


@pytest.mark.evaluation
@pytest.mark.integration
def test_agent_backtest_runs_full_episode(
    small_market_data: pd.DataFrame,
    environment_config: dict,
) -> None:
    environment = PortfolioEnv(
        small_market_data,
        environment_config,
    )

    agent = ZeroAgent(
        environment.action_space.shape[0]
    )

    result = run_agent_backtest(
        agent,
        environment,
        strategy_name="zero_agent",
    )

    assert len(result) == (
        small_market_data[
            "timestamp"
        ].nunique()
    )

    assert agent.calls == (
        len(result) - 1
    )

    assert (
        result[
            "strategy_name"
        ]
        == "zero_agent"
    ).all()

    assert (
        result[
            "portfolio_value"
        ] > 0.0
    ).all()

    assert np.isfinite(
        result[
            "portfolio_value"
        ]
    ).all()
