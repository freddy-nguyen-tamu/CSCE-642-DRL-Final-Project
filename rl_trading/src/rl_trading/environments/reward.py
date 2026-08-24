import math
import operator


def calculate_reward(
    previous_value: float,
    current_value: float,
    turnover: float,
    drawdown: float,
    turnover_penalty: float,
    drawdown_penalty: float,
):
    """Reward growth and penalize excessive risk."""
    if previous_value <= 0 or current_value <= 0:
        raise ValueError("Portfolio value must stay positive")

    log_return = math.log(current_value / previous_value)

    return float(
        math.fsum(
            [
                log_return,
                operator.neg(turnover_penalty * turnover),
                operator.neg(drawdown_penalty * drawdown),
            ]
        )
    )
