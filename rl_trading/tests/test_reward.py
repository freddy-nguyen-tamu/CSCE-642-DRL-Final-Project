from __future__ import annotations

import pytest

from rl_trading.environments.reward import (
    calculate_reward,
)


@pytest.mark.unit
def test_positive_growth_has_positive_base_reward() -> None:
    reward = calculate_reward(
        previous_value=100.0,
        current_value=110.0,
        turnover=0.0,
        drawdown=0.0,
        turnover_penalty=0.0,
        drawdown_penalty=0.0,
    )

    assert reward > 0.0


@pytest.mark.unit
def test_penalties_reduce_reward() -> None:
    base = calculate_reward(
        previous_value=100.0,
        current_value=110.0,
        turnover=1.0,
        drawdown=0.1,
        turnover_penalty=0.0,
        drawdown_penalty=0.0,
    )

    penalized = calculate_reward(
        previous_value=100.0,
        current_value=110.0,
        turnover=1.0,
        drawdown=0.1,
        turnover_penalty=0.01,
        drawdown_penalty=0.02,
    )

    assert penalized < base


@pytest.mark.negative
def test_nonpositive_portfolio_value_fails() -> None:
    with pytest.raises(
        ValueError,
        match="positive",
    ):
        calculate_reward(
            previous_value=100.0,
            current_value=0.0,
            turnover=0.0,
            drawdown=0.0,
            turnover_penalty=0.0,
            drawdown_penalty=0.0,
        )
