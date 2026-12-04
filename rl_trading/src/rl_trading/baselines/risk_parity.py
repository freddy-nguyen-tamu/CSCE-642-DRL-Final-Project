from __future__ import annotations

import numpy as np
import pandas as pd

from rl_trading.baselines.common import (
    simulate_weight_strategy,
)


def calculate_risk_parity_weights(
    close_history: pd.DataFrame,
    *,
    lookback: int = 60,
) -> np.ndarray:
    """Approximate risk parity with inverse trailing volatility."""
    if lookback < 2:
        raise ValueError(
            "lookback must be at least two"
        )

    asset_count = (
        close_history.shape[1]
    )

    equal_weights = np.full(
        asset_count,
        1.0 / asset_count,
        dtype=float,
    )

    returns = (
        close_history.pct_change(
            fill_method=None
        )
        .dropna()
        .tail(lookback)
    )

    if len(returns) < 2:
        return equal_weights

    volatility = (
        returns.std(
            ddof=1
        )
        .to_numpy(
            dtype=float
        )
    )

    if (
        not np.isfinite(
            volatility
        ).all()
        or np.any(
            volatility <= 0.0
        )
    ):
        return equal_weights

    inverse_volatility = (
        1.0 / volatility
    )

    return (
        inverse_volatility
        / inverse_volatility.sum()
    )


def run_risk_parity(
    data: pd.DataFrame,
    *,
    lookback: int = 60,
    initial_cash: float = 100000.0,
    transaction_cost_rate: float = 0.0,
    slippage_rate: float = 0.0,
    benchmark_symbol: str = "SPY",
    warmup_closes: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Run inverse volatility risk parity using trailing data."""
    def weights(
        close_history: pd.DataFrame,
    ) -> np.ndarray:
        return calculate_risk_parity_weights(
            close_history,
            lookback=lookback,
        )

    return simulate_weight_strategy(
        data,
        weights,
        "risk_parity",
        initial_cash=initial_cash,
        transaction_cost_rate=transaction_cost_rate,
        slippage_rate=slippage_rate,
        benchmark_symbol=benchmark_symbol,
        warmup_closes=warmup_closes,
    )