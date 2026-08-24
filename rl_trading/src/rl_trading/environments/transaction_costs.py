import numpy as np


def calculate_transaction_cost(
    trade_values: np.ndarray,
    rate: float,
):
    """Calculate costs and scale with turnover."""
    return float(np.abs(trade_values).sum() * rate)
