from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _save_figure(
    figure,
    path: Path,
) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    figure.tight_layout()
    figure.savefig(
        output_path,
        dpi=160,
    )
    plt.close(figure)
    return output_path


def plot_equity_curves(
    histories: dict[str, pd.DataFrame],
    path: Path,
) -> Path:
    figure, axis = plt.subplots(
        figsize=(11, 6)
    )
    for name, history in histories.items():
        axis.plot(
            pd.to_datetime(history["timestamp"]),
            history["portfolio_value"].astype(float),
            label=name,
        )
    axis.set_title("Frozen test equity curves")
    axis.set_xlabel("Date")
    axis.set_ylabel("Portfolio value")
    axis.legend()
    return _save_figure(figure, path)


def plot_drawdowns(
    histories: dict[str, pd.DataFrame],
    path: Path,
) -> Path:
    figure, axis = plt.subplots(
        figsize=(11, 6)
    )
    for name, history in histories.items():
        values = history["portfolio_value"].astype(float)
        drawdown = values / values.cummax() - 1.0
        axis.plot(
            pd.to_datetime(history["timestamp"]),
            drawdown,
            label=name,
        )
    axis.set_title("Frozen test drawdowns")
    axis.set_xlabel("Date")
    axis.set_ylabel("Drawdown")
    axis.legend()
    return _save_figure(figure, path)


def plot_validation_curves(
    curves: dict[str, pd.DataFrame],
    path: Path,
) -> Path:
    """Plot validation Sharpe versus training timesteps for every seed."""
    figure, axis = plt.subplots(
        figsize=(11, 6)
    )
    for name, curve in curves.items():
        if curve.empty:
            continue
        axis.plot(
            pd.to_numeric(
                curve["timestep"],
                errors="coerce",
            ),
            pd.to_numeric(
                curve["sharpe_ratio"],
                errors="coerce",
            ),
            label=name,
        )
    axis.set_title("Development validation Sharpe")
    axis.set_xlabel("Training timesteps")
    axis.set_ylabel("Validation Sharpe")
    axis.legend()
    return _save_figure(figure, path)
