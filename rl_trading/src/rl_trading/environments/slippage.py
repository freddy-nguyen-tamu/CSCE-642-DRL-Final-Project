import numpy as np


def apply_slippage(
    prices: np.ndarray,
    trade_directions: np.ndarray,
    rate: float,
):
    """Adjust prices and penalize trade direction."""
    # TODO and worsen execution for buys and sells.
    # TODO but keep the first model simple.
    # TODO therefore return adjusted prices.
    raise NotImplementedError
