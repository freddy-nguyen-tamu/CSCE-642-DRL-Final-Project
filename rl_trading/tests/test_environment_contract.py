from __future__ import annotations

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
