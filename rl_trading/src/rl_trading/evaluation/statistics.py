from __future__ import annotations

import math

import numpy as np
import pandas as pd

from rl_trading.evaluation.bootstrap import (
    moving_block_bootstrap_mean,
)
from rl_trading.evaluation.metrics import calculate_metrics


def aggregate_seed_metrics(
    seed_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate every numeric metric across seeds by algorithm."""
    required = {
        "algorithm",
        "seed",
    }
    missing = sorted(required.difference(seed_metrics.columns))
    if missing:
        raise ValueError(
            f"Missing seed metric columns: {missing}"
        )

    metric_columns = [
        column
        for column in seed_metrics.columns
        if column not in required
    ]

    rows = []
    for algorithm, group in seed_metrics.groupby(
        "algorithm",
        sort=True,
    ):
        row: dict[str, object] = {
            "algorithm": algorithm,
            "seed_count": int(group["seed"].nunique()),
        }
        for column in metric_columns:
            values = pd.to_numeric(
                group[column],
                errors="coerce",
            )
            row[f"{column}_mean"] = float(values.mean())
            row[f"{column}_std"] = float(values.std(ddof=1))
            row[f"{column}_median"] = float(values.median())
        rows.append(row)

    return pd.DataFrame(rows)


def _daily_return_series(
    history: pd.DataFrame,
) -> pd.Series:
    required = {
        "timestamp",
        "portfolio_value",
    }
    missing = sorted(required.difference(history.columns))
    if missing:
        raise ValueError(
            f"Missing history columns: {missing}"
        )

    working = history[
        [
            "timestamp",
            "portfolio_value",
        ]
    ].copy()
    working["timestamp"] = pd.to_datetime(
        working["timestamp"],
        errors="coerce",
    )
    if working["timestamp"].isna().any():
        raise ValueError("History contains invalid timestamps")
    if working["timestamp"].duplicated().any():
        raise ValueError("History timestamps must be unique")

    working = working.sort_values(
        "timestamp",
        kind="stable",
    ).reset_index(drop=True)
    values = pd.to_numeric(
        working["portfolio_value"],
        errors="coerce",
    )
    if values.isna().any() or not np.isfinite(
        values.to_numpy(dtype=float)
    ).all():
        raise ValueError("Portfolio values must be finite")
    if (values <= 0.0).any():
        raise ValueError("Portfolio values must be positive")

    returns = values.pct_change(
        fill_method=None
    ).iloc[1:]
    timestamps = working["timestamp"].iloc[1:]
    return pd.Series(
        returns.to_numpy(dtype=float),
        index=pd.DatetimeIndex(timestamps),
        name="return",
    )


def evaluate_outperformance(
    algorithm: str,
    rl_histories: list[pd.DataFrame],
    spy_history: pd.DataFrame,
    *,
    samples: int = 5000,
    block_size: int = 20,
    confidence: float = 0.95,
    seed: int = 2026,
    requirements: dict[str, bool] | None = None,
) -> dict[str, object]:
    """Evaluate multi-seed RL evidence against SPY on exactly paired dates."""
    if not rl_histories:
        raise ValueError("rl_histories must not be empty")

    spy_returns = _daily_return_series(spy_history)
    spy_metrics = calculate_metrics(spy_history)

    total_returns: list[float] = []
    sharpe_ratios: list[float] = []
    rl_returns: list[pd.Series] = []

    for history in rl_histories:
        returns = _daily_return_series(history)
        if not returns.index.equals(spy_returns.index):
            raise ValueError(
                "RL and SPY histories must use identical evaluation timestamps"
            )

        metrics = calculate_metrics(history)
        total_returns.append(float(metrics["total_return"]))
        sharpe_ratios.append(float(metrics["sharpe_ratio"]))
        rl_returns.append(returns)

    return_matrix = np.vstack(
        [
            returns.to_numpy(dtype=float)
            for returns in rl_returns
        ]
    )
    mean_rl_returns = return_matrix.mean(axis=0)
    daily_excess = pd.Series(
        mean_rl_returns
        - spy_returns.to_numpy(dtype=float),
        index=spy_returns.index,
    )

    bootstrap = moving_block_bootstrap_mean(
        daily_excess,
        samples=samples,
        block_size=min(
            block_size,
            len(daily_excess),
        ),
        confidence=confidence,
        seed=seed,
    )

    mean_total_return = float(np.mean(total_returns))
    finite_sharpes = np.asarray(
        [
            value
            for value in sharpe_ratios
            if math.isfinite(value)
        ],
        dtype=float,
    )
    mean_sharpe = (
        float(finite_sharpes.mean())
        if finite_sharpes.size
        else float("nan")
    )

    checks = {
        "higher_mean_total_return": (
            mean_total_return
            > float(spy_metrics["total_return"])
        ),
        "higher_mean_sharpe": (
            math.isfinite(mean_sharpe)
            and math.isfinite(float(spy_metrics["sharpe_ratio"]))
            and mean_sharpe
            > float(spy_metrics["sharpe_ratio"])
        ),
        "positive_excess_return_ci": (
            float(bootstrap["ci_lower"]) > 0.0
        ),
    }

    configured_requirements = {
        "require_higher_mean_total_return": True,
        "require_higher_mean_sharpe": True,
        "require_positive_excess_return_ci": True,
    }
    if requirements is not None:
        configured_requirements.update(
            {
                key: bool(value)
                for key, value in requirements.items()
                if key in configured_requirements
            }
        )

    required_checks = {
        "higher_mean_total_return": configured_requirements[
            "require_higher_mean_total_return"
        ],
        "higher_mean_sharpe": configured_requirements[
            "require_higher_mean_sharpe"
        ],
        "positive_excess_return_ci": configured_requirements[
            "require_positive_excess_return_ci"
        ],
    }
    supported = all(
        checks[name]
        for name, required in required_checks.items()
        if required
    )

    spy_sharpe = float(spy_metrics["sharpe_ratio"])
    return {
        "algorithm": algorithm,
        "supported": bool(supported),
        "seed_count": int(len(rl_histories)),
        "checks": checks,
        "requirements": configured_requirements,
        "mean_rl_total_return": mean_total_return,
        "spy_total_return": float(spy_metrics["total_return"]),
        "mean_rl_sharpe": (
            mean_sharpe if math.isfinite(mean_sharpe) else None
        ),
        "spy_sharpe": (
            spy_sharpe if math.isfinite(spy_sharpe) else None
        ),
        "daily_excess_return_bootstrap": bootstrap,
    }
