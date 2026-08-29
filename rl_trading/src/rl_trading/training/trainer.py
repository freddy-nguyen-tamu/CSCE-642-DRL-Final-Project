from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from rl_trading.training.callbacks import ValidationSharpeCallback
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
    agent.train(
        environment,
        **kwargs,
    )
    return agent


def train_with_validation(
    agent: Any,
    training_env: Any,
    validation_env_factory: Callable[[], Any],
    seed: int,
    *,
    max_timesteps: int,
    eval_freq: int,
    min_timesteps: int,
    patience_evals: int,
    min_improvement: float,
    output_dir: Path,
) -> dict[str, object]:
    """Train with deterministic validation and plateau-based stopping."""
    if max_timesteps < 1:
        raise ValueError("max_timesteps must be positive")
    if min_timesteps > max_timesteps:
        raise ValueError(
            "min_timesteps must not exceed max_timesteps"
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    callback = ValidationSharpeCallback(
        agent,
        validation_env_factory,
        eval_freq=eval_freq,
        min_timesteps=min_timesteps,
        patience_evals=patience_evals,
        min_improvement=min_improvement,
        output_dir=output_dir,
    )

    train_agent(
        agent,
        training_env,
        seed,
        total_timesteps=max_timesteps,
        callback=callback,
    )

    if callback.best_timestep is None:
        raise RuntimeError(
            "Training completed without a finite eligible validation Sharpe; "
            f"inspect {output_dir / 'validation_curve.csv'}"
        )

    model_timesteps = int(agent.model.num_timesteps)
    metadata = {
        "seed": int(seed),
        "best_validation_timestep": int(
            callback.best_timestep
        ),
        "best_validation_sharpe": float(
            callback.best_sharpe
        ),
        "stopped_at": model_timesteps,
        "stop_reason": (
            "validation_plateau"
            if callback.stopped_for_plateau
            else "max_training_budget"
        ),
        "validation_evaluations": int(
            len(callback.records)
        ),
        "minimum_training_timesteps": int(min_timesteps),
        "maximum_training_timesteps": int(max_timesteps),
    }

    (output_dir / "training_metadata.json").write_text(
        json.dumps(
            metadata,
            indent=2,
        ),
        encoding="utf_8",
    )

    return metadata
