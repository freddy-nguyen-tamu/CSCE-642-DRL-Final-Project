from __future__ import annotations

import numpy as np
import pandas as pd

from rl_trading.baselines.common import (
    prepare_market_panel,
    simulate_weight_strategy,
)


def run_equal_weight(
    data: pd.DataFrame,
    *,
    initial_cash: float = 100000.0,
    transaction_cost_rate: float = 0.0,
    slippage_rate: float = 0.0,
    benchmark_symbol: str = "SPY",
) -> pd.DataFrame:
    """Run equal weighting and use the same execution model."""
    _, _, symbols, _ = prepare_market_panel(
        data
    )

    target = np.full(
        len(symbols),
        1.0 / len(symbols),
        dtype=float,
    )

    def weights(
        close_history: pd.DataFrame,
    ) -> np.ndarray:
        return target.copy()

    return simulate_weight_strategy(
        data,
        weights,
        "equal_weight",
        initial_cash=initial_cash,
        transaction_cost_rate=transaction_cost_rate,
        slippage_rate=slippage_rate,
        benchmark_symbol=benchmark_symbol,
    )
