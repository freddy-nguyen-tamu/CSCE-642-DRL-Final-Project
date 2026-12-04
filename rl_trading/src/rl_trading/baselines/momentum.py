from __future__ import annotations

import numpy as np
import pandas as pd

from rl_trading.baselines.common import (
    simulate_weight_strategy,
)


def calculate_momentum_weights(
    close_history: pd.DataFrame,
    *,
    lookback: int = 20,
    top_k: int = 1,
) -> np.ndarray:
    """Rank trailing returns and allocate equally to leaders."""
    if lookback < 1:
        raise ValueError(
            "lookback must be positive"
        )

    asset_count = (
        close_history.shape[1]
    )

    if not 1 <= top_k <= asset_count:
        raise ValueError(
            "top_k must be within the asset count"
        )

    if len(close_history) <= lookback:
        return np.full(
            asset_count,
            1.0 / asset_count,
            dtype=float,
        )

    trailing_return = (
        close_history.iloc[-1]
        / close_history.iloc[
            -lookback - 1
        ]
        - 1.0
    )

    ranking = np.argsort(
        -trailing_return.to_numpy(
            dtype=float
        ),
        kind="stable",
    )

    selected = ranking[
        :top_k
    ]

    weights = np.zeros(
        asset_count,
        dtype=float,
    )

    weights[
        selected
    ] = 1.0 / top_k

    return weights


def run_momentum(
    data: pd.DataFrame,
    *,
    lookback: int = 20,
    top_k: int = 1,
    initial_cash: float = 100000.0,
    transaction_cost_rate: float = 0.0,
    slippage_rate: float = 0.0,
    benchmark_symbol: str = "SPY",
    warmup_closes: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Run momentum allocation and use trailing signals only."""
    def weights(
        close_history: pd.DataFrame,
    ) -> np.ndarray:
        return calculate_momentum_weights(
            close_history,
            lookback=lookback,
            top_k=top_k,
        )

    return simulate_weight_strategy(
        data,
        weights,
        "momentum",
        initial_cash=initial_cash,
        transaction_cost_rate=transaction_cost_rate,
        slippage_rate=slippage_rate,
        benchmark_symbol=benchmark_symbol,
        warmup_closes=warmup_closes,
    )
