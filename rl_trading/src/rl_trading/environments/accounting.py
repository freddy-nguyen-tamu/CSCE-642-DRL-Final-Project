from dataclasses import dataclass

import numpy as np


@dataclass
class PortfolioState:
    cash: float
    holdings: np.ndarray
    portfolio_value: float


def calculate_portfolio_value(
    cash: float,
    holdings: np.ndarray,
    prices: np.ndarray,
):
    """Value holdings and include remaining cash."""
    return float(cash + np.dot(holdings, prices))
