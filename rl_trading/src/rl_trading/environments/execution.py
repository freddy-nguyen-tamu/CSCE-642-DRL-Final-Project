from __future__ import annotations

import numpy as np


def rebalance_portfolio(
    current_value: float,
    current_holdings: np.ndarray,
    prices: np.ndarray,
    target_weights: np.ndarray,
) -> np.ndarray:
    """Calculate targets and keep execution isolated."""
    holdings = np.asarray(
        current_holdings,
        dtype=float,
    )

    price_values = np.asarray(
        prices,
        dtype=float,
    )

    weights = np.asarray(
        target_weights,
        dtype=float,
    )

    if holdings.shape != price_values.shape:
        raise ValueError(
            "Holdings and prices must match"
        )

    if weights.shape != price_values.shape:
        raise ValueError(
            "Weights and prices must match"
        )

    if not np.isfinite(current_value):
        raise ValueError(
            "Current value must be finite"
        )

    if current_value < 0.0:
        raise ValueError(
            "Current value must be nonnegative"
        )

    if not np.isfinite(price_values).all():
        raise ValueError("Prices must be finite")

    if np.any(price_values <= 0.0):
        raise ValueError("Prices must be positive")

    if not np.isfinite(weights).all():
        raise ValueError("Weights must be finite")

    if np.any(weights < 0.0):
        raise ValueError(
            "Long only weights must be nonnegative"
        )

    if not np.isclose(
        weights.sum(),
        1.0,
        atol=1e-8,
    ):
        raise ValueError(
            "Target weights must sum to one"
        )

    target_values = current_value * weights

    return target_values / price_values
