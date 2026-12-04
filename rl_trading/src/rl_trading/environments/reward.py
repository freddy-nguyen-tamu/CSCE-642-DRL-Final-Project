from __future__ import annotations

import math


def calculate_reward(
    previous_value: float,
    current_value: float,
    turnover: float,
    drawdown: float,
    turnover_penalty: float,
    drawdown_penalty: float,
) -> float:
    """Reward growth and penalize excessive risk."""
    numeric_values = [
        previous_value,
        current_value,
        turnover,
        drawdown,
        turnover_penalty,
        drawdown_penalty,
    ]

    if not all(
        math.isfinite(value)
        for value in numeric_values
    ):
        raise ValueError(
            "Reward inputs must be finite"
        )

    if previous_value <= 0.0:
        raise ValueError(
            "Previous portfolio value must be positive"
        )

    if current_value <= 0.0:
        raise ValueError(
            "Current portfolio value must be positive"
        )

    if turnover < 0.0:
        raise ValueError(
            "Turnover must be nonnegative"
        )

    if drawdown < 0.0:
        raise ValueError(
            "Drawdown must be nonnegative"
        )

    if turnover_penalty < 0.0:
        raise ValueError(
            "Turnover penalty must be nonnegative"
        )

    if drawdown_penalty < 0.0:
        raise ValueError(
            "Drawdown penalty must be nonnegative"
        )

    log_return = math.log(
        current_value / previous_value
    )

    return float(
        log_return
        - turnover_penalty * turnover
        - drawdown_penalty * drawdown
    )
