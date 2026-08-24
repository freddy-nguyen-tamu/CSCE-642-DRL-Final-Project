import numpy as np

from rl_trading.environments.transaction_costs import calculate_transaction_cost


def test_transaction_cost():
    """Check turnover and rate produce expected cost."""
    trade_values = np.array([100.0, 50.0])
    cost = calculate_transaction_cost(trade_values, 0.01)

    assert cost == 1.5
