from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from rl_trading.baselines.common import (
    simulate_weight_strategy,
)


def calculate_mean_variance_weights(
    close_history: pd.DataFrame,
    *,
    lookback: int = 60,
    risk_aversion: float = 5.0,
) -> np.ndarray:
    """Optimize trailing mean variance utility and remain long only."""
    if lookback < 2:
        raise ValueError(
            "lookback must be at least two"
        )

    if risk_aversion <= 0.0:
        raise ValueError(
            "risk_aversion must be positive"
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

    mean_return = (
        returns.mean().to_numpy(
            dtype=float
        )
        * 252.0
    )

    covariance = (
        returns.cov().to_numpy(
            dtype=float
        )
        * 252.0
    )

    covariance = (
        covariance
        + np.eye(
            asset_count
        ) * 1e-8
    )

    def objective(
        weights: np.ndarray,
    ) -> float:
        expected_return = float(
            np.dot(
                weights,
                mean_return,
            )
        )

        variance = float(
            weights
            @ covariance
            @ weights
        )

        utility = (
            expected_return
            - risk_aversion * variance
        )

        return -utility

    result = minimize(
        objective,
        equal_weights,
        method="SLSQP",
        bounds=[
            (0.0, 1.0)
            for _ in range(
                asset_count
            )
        ],
        constraints=[
            {
                "type": "eq",
                "fun": lambda weights: (
                    float(
                        np.sum(
                            weights
                        )
                    )
                    - 1.0
                ),
            }
        ],
        options={
            "maxiter": 100,
            "ftol": 1e-10,
        },
    )

    if not result.success:
        return equal_weights

    weights = np.clip(
        np.asarray(
            result.x,
            dtype=float,
        ),
        0.0,
        1.0,
    )

    total = float(
        weights.sum()
    )

    if (
        not np.isfinite(
            weights
        ).all()
        or total <= 0.0
    ):
        return equal_weights

    return weights / total


def run_mean_variance(
    data: pd.DataFrame,
    *,
    lookback: int = 60,
    risk_aversion: float = 5.0,
    initial_cash: float = 100000.0,
    transaction_cost_rate: float = 0.0,
    slippage_rate: float = 0.0,
    benchmark_symbol: str = "SPY",
    warmup_closes: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Run trailing long only mean variance allocation."""
    def weights(
        close_history: pd.DataFrame,
    ) -> np.ndarray:
        return calculate_mean_variance_weights(
            close_history,
            lookback=lookback,
            risk_aversion=risk_aversion,
        )

    return simulate_weight_strategy(
        data,
        weights,
        "mean_variance",
        initial_cash=initial_cash,
        transaction_cost_rate=transaction_cost_rate,
        slippage_rate=slippage_rate,
        benchmark_symbol=benchmark_symbol,
        warmup_closes=warmup_closes,
    )
