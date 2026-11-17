from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from stable_baselines3.common.callbacks import BaseCallback

from rl_trading.evaluation.backtest import run_agent_backtest
from rl_trading.evaluation.metrics import calculate_metrics
from rl_trading.evaluation.robust_validation import score_validation_windows
from rl_trading.telemetry.events import TrainingEventRecorder


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _extract_logger_metrics(callback: BaseCallback) -> dict[str, float]:
    logger = getattr(callback, "logger", None)
    values = getattr(logger, "name_to_value", {}) if logger is not None else {}
    prefixes = (
        "train/",
        "rollout/",
        "time/fps",
    )
    metrics: dict[str, float] = {}
    for key, value in values.items():
        if not str(key).startswith(prefixes):
            continue
        number = _finite_number(value)
        if number is not None:
            metrics[str(key).replace("/", "_")] = number
    return metrics


class TrainingTelemetryCallback(BaseCallback):
    """Record sparse training telemetry without coupling training to the UI."""

    def __init__(
        self,
        recorder: TrainingEventRecorder,
        *,
        phase: str,
        algorithm: str,
        seed: int,
        telemetry_freq: int,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        if telemetry_freq < 1:
            raise ValueError("telemetry_freq must be positive")
        self.recorder = recorder
        self.phase = str(phase)
        self.algorithm = str(algorithm)
        self.seed = int(seed)
        self.telemetry_freq = int(telemetry_freq)
        self._reward_window: deque[float] = deque(maxlen=100)

    def _on_training_start(self) -> None:
        self.recorder.record(
            "training_started",
            phase=self.phase,
            algorithm=self.algorithm,
            seed=self.seed,
            timestep=int(self.num_timesteps),
        )

    def _on_step(self) -> bool:
        rewards = self.locals.get("rewards")
        if rewards is not None:
            reward_array = np.asarray(rewards, dtype=float).reshape(-1)
            for reward in reward_array:
                if math.isfinite(float(reward)):
                    self._reward_window.append(float(reward))

        if self.num_timesteps % self.telemetry_freq != 0:
            return True

        infos = self.locals.get("infos") or []
        info = infos[-1] if infos and isinstance(infos[-1], dict) else {}
        action_values = self.locals.get("actions")
        if action_values is None:
            action_values = self.locals.get("action")

        payload: dict[str, Any] = {
            "mean_reward_100": (
                float(np.mean(self._reward_window))
                if self._reward_window
                else None
            ),
            "latest_reward": (
                float(self._reward_window[-1])
                if self._reward_window
                else None
            ),
            "portfolio_value": _finite_number(info.get("portfolio_value")),
            "cash": _finite_number(info.get("cash")),
            "turnover": _finite_number(info.get("turnover")),
            "transaction_cost": _finite_number(info.get("transaction_cost")),
            "drawdown": _finite_number(info.get("drawdown")),
            "target_cash_weight": _finite_number(info.get("target_cash_weight")),
            "benchmark_return": _finite_number(info.get("benchmark_return")),
            "full_target_weights": info.get("full_target_weights"),
            "market_timestamp": info.get("timestamp"),
            **_extract_logger_metrics(self),
        }

        if action_values is not None:
            action_array = np.asarray(action_values, dtype=float).reshape(-1)
            if action_array.size and np.isfinite(action_array).all():
                payload["action_mean"] = float(action_array.mean())
                payload["action_std"] = float(action_array.std())
                payload["action_min"] = float(action_array.min())
                payload["action_max"] = float(action_array.max())

        self.recorder.record(
            "training_step",
            phase=self.phase,
            algorithm=self.algorithm,
            seed=self.seed,
            timestep=int(self.num_timesteps),
            **payload,
        )
        return True

    def _on_training_end(self) -> None:
        self.recorder.record(
            "training_finished",
            phase=self.phase,
            algorithm=self.algorithm,
            seed=self.seed,
            timestep=int(self.num_timesteps),
            mean_reward_100=(
                float(np.mean(self._reward_window))
                if self._reward_window
                else None
            ),
            **_extract_logger_metrics(self),
        )


class ValidationSharpeCallback(BaseCallback):
    """Evaluate deterministic validation Sharpe during long training."""

    def __init__(
        self,
        agent_wrapper: Any,
        validation_env_factory: Callable[[], Any] | Sequence[tuple[str, Callable[[], Any], float]],
        *,
        eval_freq: int,
        min_timesteps: int,
        patience_evals: int,
        min_improvement: float,
        output_dir: Path,
        stop_on_plateau: bool = False,
        excess_return_weight: float = 0.75,
        recorder: TrainingEventRecorder | None = None,
        phase: str = "development",
        algorithm: str | None = None,
        seed: int | None = None,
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
        if callable(validation_env_factory):
            self.validation_windows = [("validation", validation_env_factory, None)]
        else:
            self.validation_windows = list(validation_env_factory)
        if not self.validation_windows:
            raise ValueError("At least one validation window is required")
        for label, factory, benchmark in self.validation_windows:
            if not str(label) or not callable(factory):
                raise ValueError("Invalid validation window factory")
            if len(self.validation_windows) > 1 and (benchmark is None or not math.isfinite(float(benchmark))):
                raise ValueError("SPY benchmark required for multi-window validation")
        self.eval_freq = int(eval_freq)
        self.min_timesteps = int(min_timesteps)
        self.patience_evals = int(patience_evals)
        self.min_improvement = float(min_improvement)
        if not isinstance(stop_on_plateau, bool):
            raise TypeError("stop_on_plateau must be a bool")
        if (isinstance(excess_return_weight, bool)
                or not math.isfinite(float(excess_return_weight))
                or float(excess_return_weight) < 0.0):
            raise ValueError("excess_return_weight must be finite and nonnegative")
        self.excess_return_weight = float(excess_return_weight)
        self.stop_on_plateau = stop_on_plateau
        self.stopped_on_plateau = False
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.recorder = recorder
        self.phase = str(phase)
        self.algorithm = algorithm
        self.seed = int(seed) if seed is not None else None

        self.records: list[dict[str, object]] = []
        self.best_sharpe = float("-inf")
        self.best_score = float("-inf")
        # Saving the best checkpoint and testing for a meaningful plateau are
        # different decisions. v9 threw away genuine gains smaller than 0.01.
        self._last_material_score = float("-inf")
        self.best_timestep: int | None = None
        self.no_improve_evals = 0
        self.plateau_active = False
        self.plateau_ever_detected = False

    def _write_curve(self) -> None:
        pd.DataFrame(self.records).to_csv(
            self.output_dir / "validation_curve.csv",
            index=False,
        )

    def _on_step(self) -> bool:
        if self.num_timesteps % self.eval_freq != 0:
            return True

        self.wrapper.model = self.model
        fold_details = []
        fold_metrics = []
        benchmarks = []
        for label, factory, benchmark in self.validation_windows:
            history = run_agent_backtest(
                self.wrapper, factory(), strategy_name=f"validation_{label}"
            )
            metrics = calculate_metrics(history)
            fold_details.append({
                "window": label,
                "sharpe_ratio": _finite_number(metrics.get("sharpe_ratio")),
                "total_return": _finite_number(metrics.get("total_return")),
                "maximum_drawdown": _finite_number(metrics.get("maximum_drawdown")),
                "turnover": _finite_number(metrics.get("turnover")),
                "spy_total_return": benchmark,
            })
            fold_metrics.append(metrics)
            benchmarks.append(benchmark)

        try:
            combined = score_validation_windows(
                fold_metrics, benchmarks,
                excess_return_weight=self.excess_return_weight,
            )
        except (ValueError, KeyError, TypeError):
            combined = {}
        score = float(combined.get("validation_score", float("nan")))
        sharpe = float(combined.get("sharpe_ratio", float("nan")))
        eligible = self.num_timesteps >= self.min_timesteps
        finite_sharpe = math.isfinite(score)

        # Preserve ANY new finite maximum as the best saved policy. The
        # min_improvement tolerance is ONLY for plateau patience, avoiding
        # v9's accidental 5k selection when its 10k/15k scores were higher.
        improved = bool(
            eligible and finite_sharpe
            and (self.best_timestep is None or score > self.best_score + 1e-12)
        )
        material_improvement = bool(
            improved and (not math.isfinite(self._last_material_score)
                          or score >= self._last_material_score + self.min_improvement)
        )
        if improved:
            self.best_score = score
            self.best_sharpe = sharpe
            self.best_timestep = int(self.num_timesteps)
            self.model.save(str(self.output_dir / "best_model"))
        if material_improvement:
            self._last_material_score = score
            self.no_improve_evals = 0
            self.plateau_active = False
        elif eligible:
            self.no_improve_evals += 1

        record = {
            "timestep": int(self.num_timesteps),
            "sharpe_ratio": sharpe if finite_sharpe else None,
            "validation_score": score if finite_sharpe else None,
            "total_return": combined.get("total_return"),
            "worst_window_sharpe": combined.get("worst_window_sharpe"),
            "worst_window_return": combined.get("worst_window_return"),
            "mean_excess_return_vs_spy": combined.get("mean_excess_return_vs_spy"),
            "worst_excess_return_vs_spy": combined.get("worst_excess_return_vs_spy"),
            "beat_spy_window_fraction": combined.get("beat_spy_window_fraction"),
            "maximum_drawdown": combined.get("maximum_drawdown"),
            "turnover": combined.get("turnover"),
            "validation_windows": fold_details,
            "eligible_for_stopping": bool(eligible),
            "improved": bool(improved),
            "material_improvement": bool(material_improvement),
            "no_improve_evals": int(self.no_improve_evals),
        }
        self.records.append(record)
        self._write_curve()

        if self.recorder is not None:
            self.recorder.record(
                "validation_evaluation",
                phase=self.phase,
                algorithm=self.algorithm,
                seed=self.seed,
                timestep=int(self.num_timesteps),
                **{key: value for key, value in record.items() if key != "timestep"},
            )

        if (
            eligible
            and self.no_improve_evals >= self.patience_evals
            and not self.plateau_active
        ):
            # Always keep the best saved checkpoint. Optional early stopping
            # prevents further drifting away from an already-good policy.
            # The research profile can still run the entire budget.
            self.plateau_active = True
            self.plateau_ever_detected = True
            if self.recorder is not None:
                self.recorder.record(
                    "validation_plateau",
                    phase=self.phase,
                    algorithm=self.algorithm,
                    seed=self.seed,
                    timestep=int(self.num_timesteps),
                    best_validation_timestep=self.best_timestep,
                    best_validation_sharpe=(
                        self.best_sharpe
                        if math.isfinite(self.best_sharpe)
                        else None
                    ),
                    best_validation_score=(
                        self.best_score if math.isfinite(self.best_score) else None
                    ),
                    training_continues=not self.stop_on_plateau,
                )
            if self.stop_on_plateau:
                self.stopped_on_plateau = True
                return False

        return True
