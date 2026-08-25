from __future__ import annotations

import importlib

import pytest


CORE_MODULES = [
    "rl_trading.config.loader",
    "rl_trading.data.validator",
    "rl_trading.data.cleaner",
    "rl_trading.data.splitter",
    "rl_trading.data.aligner",
    "rl_trading.features.returns",
    "rl_trading.features.momentum",
    "rl_trading.features.volatility",
    "rl_trading.features.pipeline",
    "rl_trading.environments.accounting",
    "rl_trading.environments.constraints",
    "rl_trading.environments.transaction_costs",
    "rl_trading.environments.slippage",
    "rl_trading.environments.execution",
    "rl_trading.environments.reward",
    "rl_trading.environments.portfolio_env",
    "rl_trading.dashboard.app",
]


@pytest.mark.smoke
@pytest.mark.parametrize(
    "module_name",
    CORE_MODULES,
)
def test_core_module_imports(
    module_name: str,
) -> None:
    module = importlib.import_module(
        module_name
    )

    assert module is not None
