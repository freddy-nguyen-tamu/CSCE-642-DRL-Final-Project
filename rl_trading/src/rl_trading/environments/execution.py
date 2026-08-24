import numpy as np


def rebalance_portfolio(
    current_value: float,
    current_holdings: np.ndarray,
    prices: np.ndarray,
    target_weights: np.ndarray,
):
    """Calculate targets and keep execution isolated."""
    # TODO and convert target weights to share quantities.
    # TODO but do not calculate reward here.
    # TODO therefore return target holdings.
    raise NotImplementedError
