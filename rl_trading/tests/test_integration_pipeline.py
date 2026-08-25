from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rl_trading.data.cleaner import (
    clean_market_data,
)
from rl_trading.environments.portfolio_env import (
    PortfolioEnv,
)
from rl_trading.features.pipeline import (
    build_features,
)


@pytest.mark.integration
def test_clean_features_environment_flow(
    long_market_data: pd.DataFrame,
) -> None:
    cleaned = clean_market_data(
        long_market_data
    )

    featured = build_features(
        cleaned
    )

    usable = featured.dropna(
        subset=[
            "return_1d",
            "volatility_10d",
        ]
    ).copy()

    config = {
        "initial_cash": 100000.0,
        "transaction_cost_rate": 0.001,
        "slippage_rate": 0.0005,
        "turnover_penalty": 0.001,
        "drawdown_penalty": 0.001,
        "feature_columns": [
            "close",
            "return_1d",
            "volatility_10d",
        ],
    }

    environment = PortfolioEnv(
        usable,
        config,
    )

    observation, _ = environment.reset(
        seed=42
    )

    assert environment.observation_space.contains(
        observation
    )

    action = np.zeros(
        environment.action_space.shape,
        dtype=np.float32,
    )

    (
        next_observation,
        reward,
        _,
        truncated,
        info,
    ) = environment.step(
        action
    )

    assert environment.observation_space.contains(
        next_observation
    )

    assert np.isfinite(reward)
    assert truncated is False
    assert info["portfolio_value"] > 0.0
