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

    assert np.isfinite(reward), (
        f"Reward must be finite but received {reward}"
    )
    assert isinstance(terminated, bool)
    assert truncated is False
    assert info["transaction_cost"] >= 0.0
    assert info["turnover"] >= 0.0
    assert info["cash"] >= 0.0, (
        f"Execution produced negative cash: {info['cash']}"
    )

    assert np.isclose(
        info["full_target_weights"].sum(),
        1.0,
    )
    assert np.isclose(
        info["target_weights"].sum()
        + info["target_cash_weight"],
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

    assert terminated is True, (
        "Environment did not terminate at the final timestamp"
    )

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


@pytest.mark.contract
def test_environment_observation_bounds_are_finite(
    small_market_data: pd.DataFrame,
    environment_config: dict,
) -> None:
    environment = PortfolioEnv(
        small_market_data,
        environment_config,
    )

    assert np.isfinite(
        environment.observation_space.low
    ).all(), (
        "Observation lower bounds must all be finite"
    )

    assert np.isfinite(
        environment.observation_space.high
    ).all(), (
        "Observation upper bounds must all be finite"
    )


@pytest.mark.contract
def test_environment_portfolio_state_bounds_are_normalized(
    small_market_data: pd.DataFrame,
    environment_config: dict,
) -> None:
    environment = PortfolioEnv(
        small_market_data,
        environment_config,
    )

    state_low = (
        environment.observation_space.low[-2:]
    )

    state_high = (
        environment.observation_space.high[-2:]
    )

    expected_low = np.array(
        [
            0.0,
            0.0,
        ],
        dtype=np.float32,
    )

    expected_high = np.array(
        [
            1.0,
            1.0,
        ],
        dtype=np.float32,
    )

    np.testing.assert_allclose(
        state_low,
        expected_low,
        err_msg=(
            "Cash ratio and drawdown lower bounds "
            "must both be zero"
        ),
    )

    np.testing.assert_allclose(
        state_high,
        expected_high,
        err_msg=(
            "Cash ratio and drawdown upper bounds "
            "must both be one"
        ),
    )


@pytest.mark.contract
def test_environment_weight_bounds_are_normalized(
    small_market_data: pd.DataFrame,
    environment_config: dict,
) -> None:
    environment = PortfolioEnv(
        small_market_data,
        environment_config,
    )

    feature_count = (
        environment._features.shape[1]
    )

    start = feature_count
    end = (
        feature_count
        + environment.asset_count
    )

    weight_low = (
        environment.observation_space.low[
            start:end
        ]
    )

    weight_high = (
        environment.observation_space.high[
            start:end
        ]
    )

    expected_low = np.zeros(
        environment.asset_count,
        dtype=np.float32,
    )

    expected_high = np.ones(
        environment.asset_count,
        dtype=np.float32,
    )

    np.testing.assert_allclose(
        weight_low,
        expected_low,
        err_msg=(
            "Long only portfolio weight lower "
            "bounds must be zero"
        ),
    )

    np.testing.assert_allclose(
        weight_high,
        expected_high,
        err_msg=(
            "Long only portfolio weight upper "
            "bounds must be one"
        ),
    )
