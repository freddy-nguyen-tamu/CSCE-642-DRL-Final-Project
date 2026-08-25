from __future__ import annotations

import numpy as np


def calculate_transaction_cost(
    trade_values: np.ndarray,
    rate: float,
) -> float:
    """Calculate costs and scale with turnover."""
    values = np.asarray(
        trade_values,
        dtype=float,
    )

    if not np.isfinite(values).all():
        raise ValueError(
            "Trade values must be finite"
        )

    if not np.isfinite(rate) or rate < 0.0:
        raise ValueError(
            "Transaction cost rate must be nonnegative"
        )

    return float(
        np.abs(values).sum() * rate
    )
