from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from stable_baselines3.common.callbacks import BaseCallback

from rl_trading.evaluation.backtest import run_agent_backtest
from rl_trading.evaluation.metrics import calculate_metrics


class ValidationSharpeCallback(BaseCallback):
    """Evaluate deterministic validation Sharpe during long training."""

    def __init__(
        self,
        agent_wrapper: Any,
        validation_env_factory: Callable[[], Any],
        *,
        eval_freq: int,
        min_timesteps: int,
        patience_evals: int,
        min_improvement: float,
        output_dir: Path,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)

        if eval_freq < 1:
            raise ValueError("eval_freq must be positive")
        if min_timesteps < 0:
            raise ValueError("min_timesteps must be nonnegative")
        if patience_evals < 1:
            raise ValueError("patience_evals must be positive")
        if min_improvement < 0.0:
            raise ValueError("min_improvement must be nonnegative")

        self.wrapper = agent_wrapper
        self.validation_env_factory = validation_env_factory
        self.eval_freq = int(eval_freq)
        self.min_timesteps = int(min_timesteps)
        self.patience_evals = int(patience_evals)
        self.min_improvement = float(min_improvement)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.records: list[dict[str, object]] = []
        self.best_sharpe = float("-inf")
        self.best_timestep: int | None = None
        self.no_improve_evals = 0
        self.stopped_for_plateau = False

    def _write_curve(self) -> None:
        pd.DataFrame(self.records).to_csv(
            self.output_dir / "validation_curve.csv",
            index=False,
        )

    def _on_step(self) -> bool:
        if self.num_timesteps % self.eval_freq != 0:
            return True

        self.wrapper.model = self.model
        validation_history = run_agent_backtest(
            self.wrapper,
            self.validation_env_factory(),
            strategy_name="validation",
        )
        validation_metrics = calculate_metrics(
            validation_history
        )
        sharpe = float(validation_metrics["sharpe_ratio"])
        eligible = self.num_timesteps >= self.min_timesteps
        finite_sharpe = math.isfinite(sharpe)

        improved = False
        if eligible and finite_sharpe:
            improved = (
                self.best_timestep is None
                or sharpe
                > self.best_sharpe + self.min_improvement
            )

        if improved:
            self.best_sharpe = sharpe
            self.best_timestep = int(self.num_timesteps)
            self.no_improve_evals = 0
            self.model.save(
                str(self.output_dir / "best_model")
            )
        elif eligible:
            self.no_improve_evals += 1

        self.records.append(
            {
                "timestep": int(self.num_timesteps),
                "sharpe_ratio": (
                    sharpe if finite_sharpe else None
                ),
                "eligible_for_stopping": bool(eligible),
                "improved": bool(improved),
                "no_improve_evals": int(self.no_improve_evals),
            }
        )
        self._write_curve()

        if (
            eligible
            and self.no_improve_evals >= self.patience_evals
        ):
            self.stopped_for_plateau = True
            return False

        return True
