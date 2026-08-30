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
    "rl_trading.baselines.common",
    "rl_trading.baselines.buy_and_hold",
    "rl_trading.baselines.equal_weight",
    "rl_trading.baselines.momentum",
    "rl_trading.baselines.mean_variance",
    "rl_trading.baselines.risk_parity",
    "rl_trading.evaluation.metrics",
    "rl_trading.evaluation.benchmark",
    "rl_trading.evaluation.backtest",
    "rl_trading.agents.ppo_agent",
    "rl_trading.agents.sac_agent",
    "rl_trading.agents.td3_agent",
    "rl_trading.agents.factory",
    "rl_trading.training.trainer",
    "rl_trading.data.dataset",
    "rl_trading.data.sources.market_source",
    "rl_trading.data.sources.fred_source",
    "rl_trading.features.technical",
    "rl_trading.features.correlations",
    "rl_trading.features.macro",
    "rl_trading.features.scaling",
    "rl_trading.training.callbacks",
    "rl_trading.training.walk_forward",
    "rl_trading.evaluation.bootstrap",
    "rl_trading.evaluation.statistics",
    "rl_trading.experiment.runner",
    "rl_trading.dashboard.app",
    "rl_trading.experiment.profiles",
    "rl_trading.telemetry.events",
    "rl_trading.telemetry.replay",
    "rl_trading.validation.sanity",
    "rl_trading.utils.runtime",
    "rl_trading.workflow",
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
