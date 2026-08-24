import numpy as np

from rl_trading.environments.accounting import calculate_portfolio_value


def test_portfolio_value():
    """Check holdings and cash produce the expected value."""
    cash = 100.0
    holdings = np.array([2.0, 1.0])
    prices = np.array([10.0, 20.0])

    value = calculate_portfolio_value(cash, holdings, prices)

    assert value == 140.0
