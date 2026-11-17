from __future__ import annotations

import math


def calculate_reward(
    previous_value: float,
    current_value: float,
    turnover: float,
    drawdown: float,
    turnover_penalty: float,
    drawdown_penalty: float,
    drawdown_increase: float | None = None,
    downside_penalty: float = 0.0,
    benchmark_log_return: float | None = None,
    benchmark_shortfall_penalty: float = 0.0,
    benchmark_outperformance_bonus: float = 0.0,
    benchmark_outperformance_cap: float = 0.01,
) -> float:
    """Reward growth and penalize excessive risk."""
    numeric_values = [
        previous_value,
        current_value,
        turnover,
        drawdown,
        turnover_penalty,
        drawdown_penalty,
        downside_penalty,
        benchmark_shortfall_penalty,
        benchmark_outperformance_bonus,
        benchmark_outperformance_cap,
    ]
    if benchmark_log_return is not None:
        numeric_values.append(benchmark_log_return)
    if drawdown_increase is not None:
        numeric_values.append(drawdown_increase)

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
        raise ValueError("Drawdown penalty must be nonnegative")
    if downside_penalty < 0.0:
        raise ValueError("Downside penalty must be nonnegative")
    if benchmark_shortfall_penalty < 0.0:
        raise ValueError("Benchmark shortfall penalty must be nonnegative")
    if benchmark_outperformance_bonus < 0.0:
        raise ValueError("Benchmark outperformance bonus must be nonnegative")
    if not 0.0 < benchmark_outperformance_cap <= 0.20:
        raise ValueError("Benchmark outperformance cap must be in (0, 0.20]")
    if benchmark_outperformance_bonus and benchmark_log_return is None:
        raise ValueError("Benchmark return required when outperformance bonus is enabled")
    if benchmark_shortfall_penalty and benchmark_log_return is None:
        raise ValueError("Benchmark return required when shortfall penalty is enabled")
    if drawdown_increase is not None and drawdown_increase < 0.0:
        raise ValueError("Drawdown increase must be nonnegative")

    log_return = math.log(
        current_value / previous_value
    )

    return float(
        log_return
        - turnover_penalty * turnover
        - drawdown_penalty * (
            drawdown if drawdown_increase is None else drawdown_increase
        )
        - downside_penalty * max(0.0, -log_return)
        # A plain subtraction of SPY's independent return would be a mostly
        # action-invariant reward baseline. Instead, the *hinge* penalizes
        # only actual underperformance and changes incentives nonlinearly.
        - benchmark_shortfall_penalty * max(
            0.0, (benchmark_log_return if benchmark_log_return is not None else 0.0)
            - log_return
        )
        # Only actual after-cost portfolio outperformance earns this bounded
        # positive differential. SPY's future return is not in observations;
        # both returns are realized before the environment emits the reward.
        # The cap prevents a one-day spike from overwhelming PPO's update.
        + benchmark_outperformance_bonus * min(
            benchmark_outperformance_cap,
            max(0.0, log_return - (
                benchmark_log_return if benchmark_log_return is not None else 0.0
            )),
        )
    )
