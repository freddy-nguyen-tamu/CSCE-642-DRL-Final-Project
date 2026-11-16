from __future__ import annotations

import hashlib
import platform
import subprocess
from functools import partial
from importlib.metadata import distributions
from io import BytesIO
from pathlib import Path

import pandas as pd

from rl_trading.agents.factory import create_agent
from rl_trading.config.loader import load_yaml
from rl_trading.environments.portfolio_env import PortfolioEnv
from rl_trading.evaluation.backtest import run_agent_backtest
from rl_trading.evaluation.metrics import calculate_metrics
from rl_trading.experiment.artifacts import validate_run_id, write_json
from rl_trading.experiment.profiles import (
    resolve_agent_profile,
    resolve_experiment_profile,
)
from rl_trading.training.trainer import train_with_validation
from rl_trading.utils.paths import CONFIG_DIR, PROJECT_ROOT
from rl_trading.utils.runtime import configure_training_runtime


REWARD_CONDITIONS = {
    "return_only": {"turnover_penalty": 0.0, "drawdown_penalty": 0.0},
    "turnover_only": {"turnover_penalty": 0.001, "drawdown_penalty": 0.0},
    "drawdown_only": {"turnover_penalty": 0.0, "drawdown_penalty": 0.001},
    "both_penalties": {"turnover_penalty": 0.001, "drawdown_penalty": 0.001},
}
VALIDATION_METRICS = ("sharpe_ratio", "total_return", "maximum_drawdown", "turnover")


def _git_provenance() -> dict[str, str | bool | None]:
    # The CLI is also usable from a submitted project archive without Git metadata.
    provenance: dict[str, str | bool | None] = {
        "git_revision": None,
        "git_worktree_dirty": None,
    }
    if not (PROJECT_ROOT.parent / ".git").exists():
        return provenance
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        provenance["git_revision"] = result.stdout.strip()
        status = subprocess.run(
            ["git", "--no-optional-locks", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        provenance["git_worktree_dirty"] = bool(status.stdout)
    except (OSError, subprocess.SubprocessError):
        pass
    return provenance


def _read_development_split(
    path: Path, start: str, end: str, symbols: set[str]
) -> tuple[pd.DataFrame, dict[str, object]]:
    # Hash the exact bytes parsed, including changes to otherwise valid inputs.
    payload = path.read_bytes()
    frame = pd.read_csv(BytesIO(payload), parse_dates=["timestamp"])
    dates = pd.to_datetime(frame["timestamp"], errors="raise")
    if frame.empty or dates.isna().any() or not dates.between(start, end).all():
        raise ValueError(f"{path.name} must contain only sessions from {start} to {end}")
    if set(frame["symbol"].astype(str)) != symbols:
        raise ValueError(f"{path.name} does not match the configured ETF universe")
    return frame, {
        "file": path.name,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "rows": len(frame),
        "sessions": dates.nunique(),
        "start": dates.min().date().isoformat(),
        "end": dates.max().date().isoformat(),
    }


def run_ppo_validation(
    run_id: str,
    *,
    dataset_dir: Path,
    results_dir: Path,
    profile_name: str = "laptop",
) -> Path:
    """Train matched PPO reward conditions using only development splits."""
    run_id = validate_run_id(run_id)
    experiment = resolve_experiment_profile(
        load_yaml(CONFIG_DIR / "experiment.yaml"),
        "laptop" if profile_name == "smoke" else profile_name,
    )
    agent_config = resolve_agent_profile(
        load_yaml(CONFIG_DIR / "ppo.yaml"), experiment["profile_name"]
    )
    if profile_name == "smoke":
        experiment.update(
            seeds=[7],
            max_training_timesteps=64,
            validation_eval_freq=32,
            validation_min_timesteps=32,
            cpu_threads=1,
        )
        agent_config.update(
            total_timesteps=64, n_steps=32, batch_size=16, policy_kwargs={"net_arch": [16]}
        )

    environment_config = load_yaml(CONFIG_DIR / "environment.yaml")
    symbols = set(load_yaml(CONFIG_DIR / "data.yaml")["symbols"])
    train_kwargs = {
        "max_timesteps": int(experiment["max_training_timesteps"]),
        "eval_freq": int(experiment["validation_eval_freq"]),
        "min_timesteps": int(experiment["validation_min_timesteps"]),
        "patience_evals": int(experiment["validation_patience_evals"]),
        "min_improvement": float(experiment["validation_min_sharpe_improvement"]),
    }
    seeds = [int(seed) for seed in experiment["seeds"]]
    run_dir = Path(results_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = run_dir / "manifest.json"
    manifest = {
        "run_id": run_id,
        "stage": "validation",
        "status": "running",
        "profile": profile_name,
        **_git_provenance(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "package_versions": {
            item.metadata["Name"]: item.version for item in distributions()
        },
        "seeds": seeds,
        "conditions": REWARD_CONDITIONS,
        "dataset_dir": str(Path(dataset_dir).resolve()),
        "config": {
            "environment": environment_config,
            "ppo": agent_config,
            "training": train_kwargs,
            "symbols": sorted(symbols),
            "split_windows": {
                split: [experiment[f"{split}_start"], experiment[f"{split}_end"]]
                for split in ("train", "validation")
            },
        },
    }
    write_json(manifest_path, manifest)

    try:
        dataset_dir = Path(dataset_dir)
        training, train_input = _read_development_split(
            dataset_dir / "development_train.csv",
            experiment["train_start"],
            experiment["train_end"],
            symbols,
        )
        validation, validation_input = _read_development_split(
            dataset_dir / "development_validation.csv",
            experiment["validation_start"],
            experiment["validation_end"],
            symbols,
        )
        manifest.update(
            inputs={
                "development_train": train_input,
                "development_validation": validation_input,
            },
            runtime=configure_training_runtime(experiment),
        )
        write_json(manifest_path, manifest)

        rows = []
        for condition, penalties in REWARD_CONDITIONS.items():
            condition_config = {**environment_config, **penalties}
            validation_env = partial(PortfolioEnv, validation, condition_config)

            for seed in seeds:
                print(f"Training {condition}, seed {seed}", flush=True)
                output_dir = run_dir / "conditions" / condition / f"seed_{seed}"
                agent = create_agent("ppo", agent_config)
                metadata = train_with_validation(
                    agent,
                    PortfolioEnv(training, condition_config),
                    validation_env,
                    seed,
                    output_dir=output_dir,
                    **train_kwargs,
                )
                manifest["runtime"]["training_device"] = str(agent.model.device)
                checkpoint_path = output_dir / "best_model.zip"
                agent.load(checkpoint_path)
                history = run_agent_backtest(
                    agent, validation_env(), strategy_name=condition
                )
                history.to_csv(output_dir / "validation_history.csv", index=False)
                metrics = calculate_metrics(history)
                rows.append(
                    {
                        "condition": condition,
                        **penalties,
                        **metadata,
                        **{key: metrics[key] for key in VALIDATION_METRICS},
                        "checkpoint": checkpoint_path.relative_to(run_dir).as_posix(),
                        "checkpoint_sha256": hashlib.sha256(
                            checkpoint_path.read_bytes()
                        ).hexdigest(),
                    }
                )

        pd.DataFrame(rows).to_csv(run_dir / "validation_summary.csv", index=False)
        manifest.update(status="complete", completed_fits=len(rows))
        write_json(manifest_path, manifest)
    except KeyboardInterrupt:
        write_json(manifest_path, {**manifest, "status": "interrupted"})
        raise
    except Exception as exc:
        write_json(
            manifest_path,
            {**manifest, "status": "failed", "error_type": type(exc).__name__},
        )
        raise
    return run_dir
