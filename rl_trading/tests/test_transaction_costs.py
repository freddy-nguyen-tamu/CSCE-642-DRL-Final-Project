from __future__ import annotations

import numpy as np
import pytest

from rl_trading.environments.transaction_costs import (
    calculate_transaction_cost,
)


@pytest.mark.unit
def test_transaction_cost_uses_absolute_turnover() -> None:
    trade_values = np.array(
        [
            100.0,
            -50.0,
        ]
    )

    cost = calculate_transaction_cost(
        trade_values,
        0.01,
    )

    assert cost == 1.5


@pytest.mark.boundary
def test_zero_transaction_rate_has_zero_cost() -> None:
    cost = calculate_transaction_cost(
        np.array([100.0, -50.0]),
        0.0,
    )

    assert cost == 0.0


@pytest.mark.negative
def test_negative_transaction_rate_fails() -> None:
    with pytest.raises(
        ValueError,
        match="nonnegative",
    ):
        calculate_transaction_cost(
            np.array([100.0]),
            -0.01,
        )
