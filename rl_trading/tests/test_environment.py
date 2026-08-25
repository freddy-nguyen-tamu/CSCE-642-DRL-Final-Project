from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rl_trading.environments.portfolio_env import (
    PortfolioEnv,
)


@pytest.mark.unit
def test_environment_reset_matches_spaces(
    small_market_data: pd.DataFrame,
    environment_config: dict,
) -> None:
    environment = PortfolioEnv(
        small_market_data,
        environment_config,
    )

    observation, info = environment.reset(
        seed=42
    )

    assert environment.observation_space.contains(
        observation
    )

    assert observation.dtype == np.float32

    assert info["portfolio_value"] == 100000.0


@pytest.mark.functional
def test_environment_step_returns_valid_gymnasium_values(
    small_market_data: pd.DataFrame,
    environment_config: dict,
) -> None:
    environment = PortfolioEnv(
        small_market_data,
        environment_config,
    )

    environment.reset(
        seed=42
    )

    action = np.zeros(
        environment.action_space.shape,
        dtype=np.float32,
    )

    (
        observation,
        reward,
        terminated,
        truncated,
        info,
    ) = environment.step(action)

    assert environment.observation_space.contains(
        observation
    )

    assert np.isfinite(reward)
    assert isinstance(terminated, bool)
    assert truncated is False
    assert info["transaction_cost"] >= 0.0
    assert info["turnover"] >= 0.0
    assert info["cash"] >= 0.0

    assert np.isclose(
        info["target_weights"].sum(),
        1.0,
    )


@pytest.mark.state_transition
def test_environment_terminates_at_final_timestamp(
    small_market_data: pd.DataFrame,
    environment_config: dict,
) -> None:
    environment = PortfolioEnv(
        small_market_data,
        environment_config,
    )

    environment.reset(
        seed=42
    )

    terminated = False

    while not terminated:
        action = np.zeros(
            environment.action_space.shape,
            dtype=np.float32,
        )

        _, _, terminated, _, _ = environment.step(
            action
        )

    assert terminated is True

    with pytest.raises(
        RuntimeError,
        match="terminated",
    ):
        environment.step(
            np.zeros(
                environment.action_space.shape,
                dtype=np.float32,
            )
        )


@pytest.mark.negative
def test_environment_rejects_wrong_action_shape(
    small_market_data: pd.DataFrame,
    environment_config: dict,
) -> None:
    environment = PortfolioEnv(
        small_market_data,
        environment_config,
    )

    environment.reset()

    with pytest.raises(
        ValueError,
        match="shape",
    ):
        environment.step(
            np.array(
                [
                    0.0,
                ]
            )
        )
