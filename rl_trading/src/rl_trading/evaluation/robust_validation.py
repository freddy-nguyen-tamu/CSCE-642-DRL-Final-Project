"""Time-ordered, disjoint validation folds and robust checkpoint scoring.

All folds must be strictly after the training period and strictly before the
frozen test. Splitting the existing development validation period (rather than
reusing training dates) preserves the project's causal scaler boundaries.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def split_validation_windows(
    frame: pd.DataFrame, *, months: int = 6, min_bars: int = 60
) -> list[tuple[str, pd.DataFrame]]:
    if isinstance(months, bool) or not isinstance(months, int) or months < 1:
        raise ValueError("validation_window_months must be positive")
    if isinstance(min_bars, bool) or not isinstance(min_bars, int) or min_bars < 2:
        raise ValueError("min_bars must be at least two")
    if frame.empty or "timestamp" not in frame.columns:
        raise ValueError("validation frame must contain timestamps")
    times = pd.to_datetime(frame["timestamp"], errors="coerce")
    if times.isna().any():
        raise ValueError("validation timestamps must be finite")
    unique_dates = pd.DatetimeIndex(times.unique()).sort_values()
    if unique_dates.has_duplicates:
        raise ValueError("validation timestamps must be unique")
    windows: list[tuple[str, pd.DataFrame]] = []
    start = pd.Timestamp(unique_dates[0])
    final = pd.Timestamp(unique_dates[-1])
    while start <= final:
        next_start = start + pd.DateOffset(months=months)
        if next_start <= start:
            raise ValueError("validation period does not advance")
        mask = (times >= start) & (times < next_start)
        part = frame.loc[mask].copy()
        dates = pd.DatetimeIndex(pd.to_datetime(part["timestamp"]).unique())
        if len(dates) < min_bars:
            raise ValueError(
                f"Validation window {start.date()} has {len(dates)} bars; "
                f"need at least {min_bars}. Increase validation_window_months."
            )
        label = f"{pd.Timestamp(dates.min()).date()}_{pd.Timestamp(dates.max()).date()}"
        windows.append((label, part))
        start = next_start
    return windows


def score_validation_windows(
    metrics: list[dict[str, Any]], benchmarks: list[float | None],
    *, excess_return_weight: float = 0.75,
) -> dict[str, float]:
    """Score each checkpoint on returns, worst fold, downside and SPY excess.

    Invalid/undefined Sharpe is deliberately not eligible for best-checkpoint
    selection. The one-fold case retains legacy Sharpe-only behavior.
    """
    if not metrics or len(metrics) != len(benchmarks):
        raise ValueError("Each validation fold needs one benchmark")
    if (isinstance(excess_return_weight, bool)
            or not math.isfinite(float(excess_return_weight))
            or float(excess_return_weight) < 0.0):
        raise ValueError("excess_return_weight must be finite and nonnegative")
    def array(field: str) -> np.ndarray:
        values = np.array([float(m[field]) for m in metrics], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite validation metric: {field}")
        return values
    sharpe = array("sharpe_ratio")
    returns = array("total_return")
    drawdowns = array("maximum_drawdown")
    turnover = array("turnover")
    if np.any(drawdowns < 0) or np.any(turnover < 0):
        raise ValueError("Negative validation risk or turnover")
    if len(metrics) == 1:
        score = float(sharpe[0])
        excess = 0.0 if benchmarks[0] is None else float(returns[0] - benchmarks[0])
        worst_excess = excess
        beat_fraction = float(excess > 0.0) if benchmarks[0] is not None else 0.0
    else:
        if any(b is None or not math.isfinite(float(b)) for b in benchmarks):
            raise ValueError("Multi-window scoring needs finite SPY returns")
        excess_per_window = returns - np.asarray(benchmarks, dtype=float)
        excess = float(np.mean(excess_per_window))
        worst_excess = float(np.min(excess_per_window))
        beat_fraction = float(np.mean(excess_per_window > 0.0))
        # Reward mean and worst-fold risk-adjusted returns; modestly penalize
        # excess drawdown and negative folds, and reward outperforming SPY.
        score = float(
            np.mean(sharpe) + 0.5 * np.min(sharpe)
            + float(excess_return_weight) * excess
            - 0.75 * np.max(drawdowns) - 1.5 * max(0.0, -float(np.min(returns)))
        )
    return {
        "validation_score": score,
        "sharpe_ratio": float(np.mean(sharpe)),
        "worst_window_sharpe": float(np.min(sharpe)),
        "total_return": float(np.mean(returns)),
        "worst_window_return": float(np.min(returns)),
        "maximum_drawdown": float(np.max(drawdowns)),
        "turnover": float(np.mean(turnover)),
        "mean_excess_return_vs_spy": excess,
        "worst_excess_return_vs_spy": worst_excess,
        "beat_spy_window_fraction": beat_fraction,
    }
