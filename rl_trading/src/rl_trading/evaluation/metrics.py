from __future__ import annotations

import math

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "timestamp",
    "portfolio_value",
}


def _safe_ratio(
    numerator: float,
    denominator: float,
) -> float:
    if (
        not math.isfinite(
            numerator
        )
        or not math.isfinite(
            denominator
        )
        or denominator == 0.0
    ):
        return float("nan")

    return float(
        numerator / denominator
    )


def calculate_metrics(
    portfolio_history: pd.DataFrame,
    *,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> dict[str, float]:
    """Calculate portfolio metrics and use one definition set."""
    missing = sorted(
        REQUIRED_COLUMNS.difference(
            portfolio_history.columns
        )
    )

    if missing:
        raise ValueError(
            f"Missing metric columns: {missing}"
        )

    if periods_per_year <= 0:
        raise ValueError(
            "periods_per_year must be positive"
        )

    if not math.isfinite(
        risk_free_rate
    ):
        raise ValueError(
            "risk_free_rate must be finite"
        )

    history = portfolio_history.copy()

    history["timestamp"] = pd.to_datetime(
        history["timestamp"],
        errors="coerce",
    )

    if history["timestamp"].isna().any():
        raise ValueError(
            "Portfolio history has invalid timestamps"
        )

    history = history.sort_values(
        "timestamp",
        kind="stable",
    ).reset_index(drop=True)

    if len(history) < 2:
        raise ValueError(
            "Portfolio history needs at least two rows"
        )

    if history["timestamp"].duplicated().any():
        raise ValueError(
            "Portfolio history timestamps must be unique"
        )

    values = pd.to_numeric(
        history["portfolio_value"],
        errors="coerce",
    )

    if values.isna().any():
        raise ValueError(
            "Portfolio history has invalid values"
        )

    value_array = values.to_numpy(
        dtype=float
    )

    if not np.isfinite(
        value_array
    ).all():
        raise ValueError(
            "Portfolio values must be finite"
        )

    if np.any(
        value_array <= 0.0
    ):
        raise ValueError(
            "Portfolio values must be positive"
        )

    returns = values.pct_change(
        fill_method=None
    ).dropna()

    return_array = returns.to_numpy(
        dtype=float
    )

    if not np.isfinite(
        return_array
    ).all():
        raise ValueError(
            "Portfolio returns must be finite"
        )

    periods = len(returns)

    total_return = float(
        values.iloc[-1]
        / values.iloc[0]
        - 1.0
    )

    cagr = float(
        (
            values.iloc[-1]
            / values.iloc[0]
        )
        ** (
            periods_per_year
            / periods
        )
        - 1.0
    )

    annualized_return = float(
        returns.mean()
        * periods_per_year
    )

    annualized_volatility = float(
        returns.std(
            ddof=1
        )
        * math.sqrt(
            periods_per_year
        )
    )

    periodic_risk_free = (
        (1.0 + risk_free_rate)
        ** (
            1.0 / periods_per_year
        )
        - 1.0
    )

    excess_returns = (
        returns
        - periodic_risk_free
    )

    excess_std = float(
        excess_returns.std(
            ddof=1
        )
    )

    sharpe_ratio = (
        float(
            excess_returns.mean()
            / excess_std
            * math.sqrt(
                periods_per_year
            )
        )
        if (
            len(excess_returns) > 1
            and excess_std > 0.0
            and math.isfinite(
                excess_std
            )
        )
        else float("nan")
    )

    downside = np.minimum(
        return_array
        - periodic_risk_free,
        0.0,
    )

    downside_deviation = float(
        math.sqrt(
            float(
                np.mean(
                    downside ** 2
                )
            )
        )
        * math.sqrt(
            periods_per_year
        )
    )

    annualized_excess_return = float(
        excess_returns.mean()
        * periods_per_year
    )

    sortino_ratio = _safe_ratio(
        annualized_excess_return,
        downside_deviation,
    )

    running_peak = values.cummax()

    drawdown_series = (
        values
        / running_peak
        - 1.0
    )

    maximum_drawdown = float(
        abs(
            drawdown_series.min()
        )
    )

    calmar_ratio = _safe_ratio(
        cagr,
        maximum_drawdown,
    )

    turnover = (
        float(
            pd.to_numeric(
                history["turnover"],
                errors="coerce",
            ).sum()
        )
        if "turnover" in history.columns
        else 0.0
    )

    transaction_costs = (
        float(
            pd.to_numeric(
                history[
                    "transaction_cost"
                ],
                errors="coerce",
            ).sum()
        )
        if (
            "transaction_cost"
            in history.columns
        )
        else 0.0
    )

    win_rate = float(
        (
            returns > 0.0
        ).mean()
    )

    beta_to_benchmark = float(
        "nan"
    )

    correlation_to_benchmark = float(
        "nan"
    )

    if (
        "benchmark_return"
        in history.columns
    ):
        benchmark = pd.to_numeric(
            history.loc[
                returns.index,
                "benchmark_return",
            ],
            errors="coerce",
        )

        valid = (
            returns.notna()
            & benchmark.notna()
        )

        paired_returns = returns.loc[
            valid
        ]

        paired_benchmark = benchmark.loc[
            valid
        ]

        if len(
            paired_returns
        ) >= 2:
            benchmark_variance = float(
                paired_benchmark.var(
                    ddof=1
                )
            )

            if (
                benchmark_variance > 0.0
                and math.isfinite(
                    benchmark_variance
                )
            ):
                covariance = float(
                    paired_returns.cov(
                        paired_benchmark
                    )
                )

                beta_to_benchmark = (
                    covariance
                    / benchmark_variance
                )

            correlation = (
                paired_returns.corr(
                    paired_benchmark
                )
            )

            if pd.notna(
                correlation
            ):
                correlation_to_benchmark = (
                    float(
                        correlation
                    )
                )

    return {
        "total_return": total_return,
        "cagr": cagr,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_volatility,
        "sharpe_ratio": sharpe_ratio,
        "sortino_ratio": sortino_ratio,
        "calmar_ratio": calmar_ratio,
        "maximum_drawdown": maximum_drawdown,
        "turnover": turnover,
        "transaction_costs": transaction_costs,
        "win_rate": win_rate,
        "beta_to_benchmark": beta_to_benchmark,
        "correlation_to_benchmark": correlation_to_benchmark,
    }