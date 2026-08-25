from __future__ import annotations

import numpy as np


def apply_slippage(
    prices: np.ndarray,
    trade_directions: np.ndarray,
    rate: float,
) -> np.ndarray:
    """Adjust prices and penalize trade direction."""
    price_values = np.asarray(
        prices,
        dtype=float,
    )

    directions = np.asarray(
        trade_directions,
        dtype=float,
    )

    if price_values.shape != directions.shape:
        raise ValueError(
            "Prices and trade directions must match"
        )

    if not np.isfinite(price_values).all():
        raise ValueError("Prices must be finite")

    if np.any(price_values <= 0.0):
        raise ValueError("Prices must be positive")

    if not np.isfinite(directions).all():
        raise ValueError(
            "Trade directions must be finite"
        )

    if not np.isfinite(rate) or rate < 0.0:
        raise ValueError(
            "Slippage rate must be nonnegative"
        )

    signed_direction = np.sign(directions)

    return price_values * (
        1.0 + rate * signed_direction
    )
