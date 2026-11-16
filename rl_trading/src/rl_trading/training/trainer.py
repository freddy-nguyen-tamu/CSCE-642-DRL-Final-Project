from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Sequence

from stable_baselines3.common.callbacks import CallbackList

from rl_trading.telemetry.events import TrainingEventRecorder
from rl_trading.training.callbacks import (
    TrainingTelemetryCallback,
    ValidationSharpeCallback,
)
from rl_trading.utils.reproducibility import set_seed


def train_agent(
    agent: Any,
    environment: Any,
    seed: int,
    **kwargs,
) -> Any:
    """Train one agent with an explicit reproducibility seed."""
    set_seed(seed)

    if hasattr(agent, "config"):
        agent.config = dict(agent.config)
        agent.config["seed"] = int(seed)

    environment.reset(seed=seed)
    agent.train(environment, **kwargs)
    return agent


def train_with_validation(
    agent: Any,
    training_env: Any,
    validation_env_factory: Callable[[], Any] | Sequence[tuple[str, Callable[[], Any], float]],
    seed: int,
    *,
    max_timesteps: int,
    eval_freq: int,
    min_timesteps: int,
    patience_evals: int,
    min_improvement: float,
    output_dir: Path,
    stop_on_plateau: bool = False,
    excess_return_weight: float = 0.75,
    recorder: TrainingEventRecorder | None = None,
    phase: str = "development",
    algorithm: str = "agent",
    telemetry_freq: int = 1000,
) -> dict[str, object]:
    """Train with deterministic validation and plateau diagnostics."""
    if max_timesteps < 1:
        raise ValueError("max_timesteps must be positive")
    if min_timesteps > max_timesteps:
        raise ValueError(
            "min_timesteps must not exceed max_timesteps"
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    validation_callback = ValidationSharpeCallback(
        agent,
        validation_env_factory,
        eval_freq=eval_freq,
        min_timesteps=min_timesteps,
        patience_evals=patience_evals,
        min_improvement=min_improvement,
        output_dir=output_dir,
        stop_on_plateau=stop_on_plateau,
        excess_return_weight=excess_return_weight,
        recorder=recorder,
        phase=phase,
        algorithm=algorithm,
        seed=seed,
    )

    callbacks: list[Any] = [validation_callback]
    if recorder is not None:
        callbacks.insert(
            0,
            TrainingTelemetryCallback(
                recorder,
                phase=phase,
                algorithm=algorithm,
                seed=seed,
                telemetry_freq=telemetry_freq,
            ),
        )
    callback = (
        callbacks[0]
        if len(callbacks) == 1
        else CallbackList(callbacks)
    )

    train_agent(
        agent,
        training_env,
        seed,
        total_timesteps=max_timesteps,
        callback=callback,
    )

    if validation_callback.best_timestep is None:
        raise RuntimeError(
            "Training completed without a finite eligible validation Sharpe; "
            f"inspect {output_dir / 'validation_curve.csv'}"
        )

    model_timesteps = int(agent.model.num_timesteps)
    best_record = next(
        row for row in validation_callback.records
        if row["timestep"] == validation_callback.best_timestep
    )
    metadata = {
        "seed": int(seed),
        "best_validation_timestep": int(
            validation_callback.best_timestep
        ),
        "best_validation_sharpe": float(
            validation_callback.best_sharpe
        ),
        "best_validation_score": float(validation_callback.best_score),
        "best_mean_excess_return_vs_spy": best_record.get("mean_excess_return_vs_spy"),
        "best_worst_excess_return_vs_spy": best_record.get("worst_excess_return_vs_spy"),
        "best_beat_spy_window_fraction": best_record.get("beat_spy_window_fraction"),
        "validation_excess_return_weight": float(excess_return_weight),
        "validation_window_count": len(validation_callback.validation_windows),
        "stopped_at": model_timesteps,
        "stop_reason": (
            "validation_plateau"
            if validation_callback.stopped_on_plateau
            else (
                "max_training_budget"
                if model_timesteps >= int(max_timesteps)
                else "external_stop"
            )
        ),
        "validation_plateau_observed": bool(
            validation_callback.plateau_ever_detected
        ),
        "validation_evaluations": int(
            len(validation_callback.records)
        ),
        "minimum_training_timesteps": int(min_timesteps),
        "maximum_training_timesteps": int(max_timesteps),
    }

    (output_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf_8",
    )

    return metadata
