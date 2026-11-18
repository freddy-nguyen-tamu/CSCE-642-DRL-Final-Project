from __future__ import annotations

import numpy as np
import pandas as pd

from rl_trading.baselines.common import (
    prepare_market_panel,
    simulate_weight_strategy,
)


def run_buy_and_hold(
    data: pd.DataFrame,
    *,
    benchmark_symbol: str = "SPY",
    initial_cash: float = 100000.0,
    transaction_cost_rate: float = 0.0,
    slippage_rate: float = 0.0,
) -> pd.DataFrame:
    """Run one asset buy and hold and return portfolio history."""
    _, _, symbols, _ = prepare_market_panel(
        data
    )

    if benchmark_symbol not in symbols:
        raise ValueError(
            f"Unknown benchmark symbol: {benchmark_symbol}"
        )

    benchmark_index = symbols.index(
        benchmark_symbol
    )

    target = np.zeros(
        len(symbols),
        dtype=float,
    )

    target[
        benchmark_index
    ] = 1.0

    def weights(
        close_history: pd.DataFrame,
    ) -> np.ndarray:
        return target.copy()

    return simulate_weight_strategy(
        data,
        weights,
        "buy_and_hold",
        initial_cash=initial_cash,
        transaction_cost_rate=transaction_cost_rate,
        slippage_rate=slippage_rate,
        benchmark_symbol=benchmark_symbol,
        rebalance_each_session=False,
    )
