from __future__ import annotations

import numpy as np
import pytest

from rl_trading.environments.accounting import (
    calculate_portfolio_value,
)


@pytest.mark.unit
def test_portfolio_value() -> None:
    cash = 100.0

    holdings = np.array(
        [
            2.0,
            1.0,
        ]
    )

    prices = np.array(
        [
            10.0,
            20.0,
        ]
    )

    value = calculate_portfolio_value(
        cash,
        holdings,
        prices,
    )

    assert value == 140.0


@pytest.mark.unit
def test_cash_only_portfolio_value() -> None:
    value = calculate_portfolio_value(
        500.0,
        np.array([0.0, 0.0]),
        np.array([10.0, 20.0]),
    )

    assert value == 500.0
