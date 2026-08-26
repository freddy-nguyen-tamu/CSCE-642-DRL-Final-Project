from __future__ import annotations

import warnings

import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

from rl_trading.environments.portfolio_env import (
    PortfolioEnv,
)


@pytest.mark.contract
def test_environment_matches_gymnasium_contract(
    small_market_data: pd.DataFrame,
    environment_config: dict,
) -> None:
    environment = PortfolioEnv(
        small_market_data,
        environment_config,
    )

    check_env(
        environment,
        skip_render_check=True,
    )


@pytest.mark.regression
def test_environment_checker_has_no_infinite_bound_warning(
    small_market_data: pd.DataFrame,
    environment_config: dict,
) -> None:
    environment = PortfolioEnv(
        small_market_data,
        environment_config,
    )

    with warnings.catch_warnings(
        record=True
    ) as captured:
        warnings.simplefilter(
            "always"
        )

        check_env(
            environment,
            skip_render_check=True,
        )

    messages = [
        str(item.message)
        for item in captured
    ]

    infinite_bound_messages = [
        message
        for message in messages
        if "infinity" in message.casefold()
    ]

    assert not infinite_bound_messages, (
        "Gymnasium reported infinite observation "
        f"bounds: {infinite_bound_messages}"
    )
