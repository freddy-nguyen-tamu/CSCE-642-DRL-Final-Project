from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rl_trading.agents.factory import create_agent
from rl_trading.baselines.buy_and_hold import run_buy_and_hold
from rl_trading.baselines.equal_weight import run_equal_weight
from rl_trading.baselines.mean_variance import run_mean_variance
from rl_trading.baselines.momentum import run_momentum
from rl_trading.baselines.risk_parity import run_risk_parity
from rl_trading.config.loader import load_yaml
from rl_trading.dashboard.app import render_experiment_dashboard
from rl_trading.environments.portfolio_env import PortfolioEnv
from rl_trading.evaluation.backtest import run_agent_backtest
from rl_trading.evaluation.metrics import calculate_metrics
from rl_trading.evaluation.robust_validation import split_validation_windows
from rl_trading.evaluation.plots import (
    plot_drawdowns,
    plot_equity_curves,
    plot_validation_curves,
)
from rl_trading.evaluation.statistics import (
    aggregate_seed_metrics,
    evaluate_outperformance,
)
from rl_trading.experiment.artifacts import (
    snapshot_configs,
    validate_run_id,
    write_json,
)
from rl_trading.experiment.strategy_contract import strategy_provenance
from rl_trading.experiment.profiles import (
    resolve_agent_profile,
    resolve_experiment_profile,
)
from rl_trading.telemetry.events import TrainingEventRecorder
from rl_trading.training.callbacks import TrainingTelemetryCallback
from rl_trading.training.trainer import train_agent, train_with_validation
from rl_trading.utils.paths import CONFIG_DIR, DATA_DIR, MODELS_DIR, RESULTS_DIR
from rl_trading.utils.runtime import configure_training_runtime


BASELINE_RUNNERS = {
    "buy_and_hold": ("SPY buy and hold", run_buy_and_hold),
    "equal_weight": ("equal weight", run_equal_weight),
    "momentum": ("momentum", run_momentum),
    "mean_variance": ("mean variance", run_mean_variance),
    "risk_parity": ("risk parity", run_risk_parity),
}


def _read_dataset(name: str) -> pd.DataFrame:
    path = DATA_DIR / "processed" / "research" / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, parse_dates=["timestamp"])


def _build_environment(frame: pd.DataFrame, config: dict[str, Any]) -> PortfolioEnv:
    return PortfolioEnv(frame, config)


def _mean_seed_history(
    histories: list[pd.DataFrame],
    *,
    strategy_name: str,
) -> pd.DataFrame:
    if not histories:
        raise ValueError("histories must not be empty")

    normalized: list[np.ndarray] = []
    expected_timestamps: tuple[pd.Timestamp, ...] | None = None
    for history in histories:
        frame = history[["timestamp", "portfolio_value"]].copy()
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
        if frame["timestamp"].isna().any():
            raise ValueError("Seed history contains invalid timestamps")
        frame = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
        timestamps = tuple(frame["timestamp"])

        if expected_timestamps is None:
            expected_timestamps = timestamps
        elif timestamps != expected_timestamps:
            raise ValueError("Seed histories must use identical timestamps")

        normalized.append(frame["portfolio_value"].to_numpy(dtype=float))

    values = np.vstack(normalized).mean(axis=0)
    return pd.DataFrame(
        {
            "timestamp": list(expected_timestamps or ()),
            "portfolio_value": values,
            "strategy_name": strategy_name,
        }
    )


def _run_baselines(
    test: pd.DataFrame,
    experiment_config: dict[str, Any],
    environment_config: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    baseline_kwargs = {
        "initial_cash": environment_config["initial_cash"],
        "transaction_cost_rate": environment_config["transaction_cost_rate"],
        "slippage_rate": environment_config["slippage_rate"],
        "benchmark_symbol": environment_config["benchmark_symbol"],
    }

    results: dict[str, pd.DataFrame] = {}
    for baseline_key in experiment_config["baselines"]:
        if baseline_key not in BASELINE_RUNNERS:
            raise ValueError(f"Unknown baseline: {baseline_key}")
        display_name, baseline_runner = BASELINE_RUNNERS[baseline_key]
        results[display_name] = baseline_runner(test, **baseline_kwargs)

    if "SPY buy and hold" not in results:
        raise ValueError("buy_and_hold must remain configured for the SPY benchmark")
    return results


def _agent_config(algorithm: str, profile_name: str) -> dict[str, Any]:
    base = load_yaml(CONFIG_DIR / f"{algorithm}.yaml")
    return resolve_agent_profile(base, profile_name)


def run_full_experiment(
    run_id: str,
    *,
    profile_name: str | None = None,
    warm_start_run_id: str | None = None,
) -> dict[str, dict[str, object]]:
    """Run training, freeze selection, refit, then open the test exactly once."""
    run_id = validate_run_id(run_id)
    if warm_start_run_id is not None:
        warm_start_run_id = validate_run_id(warm_start_run_id)
        if warm_start_run_id == run_id:
            raise ValueError("Warm-start source must differ from new run ID")
    raw_experiment_config = load_yaml(CONFIG_DIR / "experiment.yaml")
    experiment_config = resolve_experiment_profile(
        raw_experiment_config,
        profile_name,
    )
    environment_config = load_yaml(CONFIG_DIR / "environment.yaml")
    training_environment_config = dict(environment_config)
    training_environment_config["training_episode_bars"] = int(
        experiment_config.get("training_episode_bars", 0)
    )
    runtime_info = configure_training_runtime(experiment_config)

    run_dir = RESULTS_DIR / "experiments" / run_id
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(
            f"Experiment run already exists and will not be overwritten: {run_dir}"
        )
    model_root = MODELS_DIR / "best" / run_id
    parent_checkpoints: dict[tuple[str, int], Path] = {}
    if warm_start_run_id is not None:
        parent_dir = RESULTS_DIR / "experiments" / warm_start_run_id
        parent_manifest_path = parent_dir / "run_manifest.json"
        if not parent_manifest_path.is_file():
            raise FileNotFoundError(
                f"Warm-start run manifest does not exist: {parent_manifest_path}"
            )
        import json
        parent_manifest = json.loads(parent_manifest_path.read_text(encoding="utf_8"))
        if parent_manifest.get("status") not in {"development_complete", "complete", "interrupted"}:
            raise ValueError("Warm-start parent must have saved development checkpoints")
        for source_algorithm in experiment_config["agents"]:
            for source_seed in experiment_config["seeds"]:
                checkpoint = (
                    parent_dir / "development" / source_algorithm /
                    f"seed_{source_seed}" / "best_model.zip"
                )
                if not checkpoint.is_file() or checkpoint.is_symlink():
                    raise FileNotFoundError(
                        f"Missing compatible development checkpoint: {checkpoint}"
                    )
                parent_checkpoints[(source_algorithm, int(source_seed))] = checkpoint

    run_dir.mkdir(parents=True, exist_ok=True)
    snapshot_configs(
        CONFIG_DIR,
        run_dir / "configs",
        [
            "data.yaml",
            "environment.yaml",
            "experiment.yaml",
            "ppo.yaml",
            "sac.yaml",
            "td3.yaml",
        ],
    )

    # Record the exact installed strategy source hashes in every experiment.
    # Archived runs can now reveal if the intended patch was not applied.
    provenance = strategy_provenance(environment_config)
    write_json(run_dir / "strategy_provenance.json", provenance)

    recorder = TrainingEventRecorder(run_dir, run_id)
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "profile": experiment_config["profile_name"],
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "development_training",
        "selection_frozen": False,
        "test_data_loaded": False,
        "replay_path": str(recorder.event_path),
        "runtime": runtime_info,
        "warm_start_run_id": warm_start_run_id,
        "strategy_provenance": provenance,
    }
    write_json(run_dir / "run_manifest.json", manifest)
    recorder.record(
        "run_started",
        phase="development",
        profile=experiment_config["profile_name"],
        agents=experiment_config["agents"],
        seeds=experiment_config["seeds"],
        max_training_timesteps=experiment_config["max_training_timesteps"],
        warm_start_run_id=warm_start_run_id,
        runtime=runtime_info,
    )

    try:
        development_train = _read_dataset("development_train")
        development_validation = _read_dataset("development_validation")
        # The frozen final-test set is NOT loaded in development-only runs.
        final_pretest = None
        if not experiment_config.get("development_only", False):
            final_pretest = _read_dataset("final_pretest")

        validation_windows = split_validation_windows(
            development_validation,
            months=int(experiment_config.get("validation_window_months", 12)),
            min_bars=int(experiment_config.get("validation_min_bars_per_window", 60)),
        )
        # Compute comparable SPY buy/hold once per window, including costs.
        validation_factories = []
        window_manifest = []
        for label, frame in validation_windows:
            benchmark_history = run_buy_and_hold(
                frame,
                initial_cash=float(environment_config["initial_cash"]),
                transaction_cost_rate=float(environment_config["transaction_cost_rate"]),
                slippage_rate=float(environment_config["slippage_rate"]),
                benchmark_symbol=str(environment_config["benchmark_symbol"]),
            )
            benchmark_return = float(calculate_metrics(benchmark_history)["total_return"])
            validation_factories.append((
                label,
                lambda selected=frame: _build_environment(selected, environment_config),
                benchmark_return,
            ))
            window_manifest.append({
                "window": label,
                "start": str(pd.Timestamp(frame["timestamp"].min()).date()),
                "end": str(pd.Timestamp(frame["timestamp"].max()).date()),
                "spy_total_return": benchmark_return,
            })
        write_json(run_dir / "development" / "validation_windows.json", window_manifest)
        recorder.record("validation_windows_defined", phase="development", windows=window_manifest)

        development_rows: list[dict[str, Any]] = []
        validation_curves: dict[str, pd.DataFrame] = {}

        for algorithm in experiment_config["agents"]:
            algorithm_config = _agent_config(
                algorithm,
                experiment_config["profile_name"],
            )
            for seed in experiment_config["seeds"]:
                output_dir = run_dir / "development" / algorithm / f"seed_{seed}"
                recorder.record(
                    "development_run_started",
                    phase="development",
                    algorithm=algorithm,
                    seed=int(seed),
                    max_timesteps=int(experiment_config["max_training_timesteps"]),
                )
                agent = create_agent(algorithm, algorithm_config)
                training_env = _build_environment(
                    development_train, training_environment_config
                )
                if warm_start_run_id is not None:
                    checkpoint_path = parent_checkpoints[(algorithm, int(seed))]
                    # SB3 validates observation/action spaces on loading. Never
                    # silently adapt an old policy to incompatible new features.
                    agent.load(checkpoint_path, environment=training_env)
                    recorder.record(
                        "warm_start_loaded", phase="development",
                        algorithm=algorithm, seed=int(seed),
                        source_run_id=warm_start_run_id,
                        checkpoint=str(checkpoint_path),
                    )
                metadata = train_with_validation(
                    agent,
                    training_env,
                    validation_factories,
                    int(seed),
                    max_timesteps=int(experiment_config["max_training_timesteps"]),
                    eval_freq=int(experiment_config["validation_eval_freq"]),
                    min_timesteps=int(experiment_config["validation_min_timesteps"]),
                    patience_evals=int(experiment_config["validation_patience_evals"]),
                    min_improvement=float(
                        experiment_config["validation_min_sharpe_improvement"]
                    ),
                    stop_on_plateau=bool(
                        experiment_config.get("validation_early_stop", False)
                    ),
                    excess_return_weight=float(
                        experiment_config.get("validation_excess_return_weight", 0.75)
                    ),
                    output_dir=output_dir,
                    recorder=recorder,
                    phase="development",
                    algorithm=algorithm,
                    telemetry_freq=int(experiment_config["telemetry_freq"]),
                )
                development_rows.append({"algorithm": algorithm, **metadata})
                validation_curves[f"{algorithm.upper()} seed {seed}"] = pd.read_csv(
                    output_dir / "validation_curve.csv"
                )
                # metadata already contains seed. Build one merged payload before
                # calling record() so Python never receives the same keyword twice.
                finished_fields = {
                    "phase": "development",
                    "algorithm": algorithm,
                    "seed": int(seed),
                    "timestep": int(metadata["stopped_at"]),
                }
                finished_fields.update(
                    {
                        key: value
                        for key, value in metadata.items()
                        if key not in finished_fields
                    }
                )
                recorder.record(
                    "development_run_finished",
                    **finished_fields,
                )

        development_frame = pd.DataFrame(development_rows)
        development_dir = run_dir / "development"
        development_dir.mkdir(parents=True, exist_ok=True)
        development_frame.to_csv(
            development_dir / "development_summary.csv",
            index=False,
        )
        write_json(
            development_dir / "development_summary.json",
            development_rows,
        )

        algorithm_timesteps: dict[str, int] = {}
        for algorithm, group in development_frame.groupby("algorithm", sort=True):
            best_steps = pd.to_numeric(
                group["best_validation_timestep"],
                errors="raise",
            ).to_numpy(dtype=int)
            if len(best_steps) != len(experiment_config["seeds"]):
                raise RuntimeError(f"Incomplete development seeds for {algorithm}")
            algorithm_timesteps[algorithm] = int(np.median(best_steps))

        selection_plan = {
            "frozen": True,
            "test_data_used_for_selection": False,
            "profile": experiment_config["profile_name"],
            "selection_metric": "robust_validation_score",
            "validation_excess_return_weight": float(
                experiment_config.get("validation_excess_return_weight", 0.75)
            ),
            "development_spy_outperformance": {
                str(alg): {
                    "mean_excess_return": float(group["best_mean_excess_return_vs_spy"].mean()),
                    "beat_spy_window_fraction": float(group["best_beat_spy_window_fraction"].mean()),
                    "all_seeds_positive_excess": bool(
                        (group["best_mean_excess_return_vs_spy"] > 0).all()
                    ),
                }
                for alg, group in development_frame.groupby("algorithm", sort=True)
                if "best_mean_excess_return_vs_spy" in group
                and group["best_mean_excess_return_vs_spy"].notna().all()
            },
            "validation_windows": window_manifest,
            "development_only": bool(experiment_config.get("development_only", False)),
            "warm_start_run_id": warm_start_run_id,
            "selection_rule": "median best validation timestep across configured seeds",
            "development_train_end": experiment_config["train_end"],
            "validation_start": experiment_config["validation_start"],
            "validation_end": experiment_config["validation_end"],
            "algorithm_timesteps": algorithm_timesteps,
        }
        write_json(run_dir / "selection_plan.json", selection_plan)
        plot_validation_curves(
            validation_curves,
            run_dir / "figures" / "validation_curves.png",
        )
        recorder.record(
            "selection_frozen",
            phase="selection",
            selection_plan=selection_plan,
        )
        manifest.update(
            {
                "status": "selection_frozen",
                "selection_frozen": True,
            }
        )
        write_json(run_dir / "run_manifest.json", manifest)

        if experiment_config.get("development_only", False):
            # Never access the frozen test during iterative research. This
            # completed development replay remains inspectable and publishable.
            recorder.record(
                "development_only_complete",
                phase="development",
                selection_plan=selection_plan,
            )
            recorder.finalize(replay_complete=True)
            manifest.update({
                "status": "development_complete",
                "test_data_loaded": False,
                "replay_complete": True,
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            })
            write_json(run_dir / "run_manifest.json", manifest)
            return {}

        # Protocol boundary: the frozen test is intentionally opened only after
        # selection_plan.json exists and no further tuning decisions are allowed.
        final_test = _read_dataset("final_test")
        recorder.record(
            "frozen_test_opened",
            phase="final_test",
            test_start=experiment_config["test_start"],
            test_end=experiment_config["test_end"],
        )
        manifest.update(
            {
                "status": "final_refit_and_test",
                "test_data_loaded": True,
            }
        )
        write_json(run_dir / "run_manifest.json", manifest)

        if final_pretest is None:
            raise RuntimeError("Final pretest data unavailable in final-test run")
        final_dir = run_dir / "final"
        histories_dir = final_dir / "histories"
        histories_dir.mkdir(parents=True, exist_ok=True)

        seed_metric_rows: list[dict[str, Any]] = []
        refit_rows: list[dict[str, Any]] = []
        rl_histories: dict[str, list[pd.DataFrame]] = {}

        for algorithm in experiment_config["agents"]:
            algorithm_config = _agent_config(
                algorithm,
                experiment_config["profile_name"],
            )
            rl_histories[algorithm] = []
            selected_timesteps = int(selection_plan["algorithm_timesteps"][algorithm])

            for seed in experiment_config["seeds"]:
                recorder.record(
                    "refit_run_started",
                    phase="final_refit",
                    algorithm=algorithm,
                    seed=int(seed),
                    selected_timesteps=selected_timesteps,
                )
                agent = create_agent(algorithm, algorithm_config)
                refit_env = _build_environment(final_pretest, training_environment_config)
                if warm_start_run_id is not None:
                    agent.load(parent_checkpoints[(algorithm, int(seed))], environment=refit_env)
                telemetry_callback = TrainingTelemetryCallback(
                    recorder,
                    phase="final_refit",
                    algorithm=algorithm,
                    seed=int(seed),
                    telemetry_freq=int(experiment_config["telemetry_freq"]),
                )
                train_agent(
                    agent,
                    refit_env,
                    int(seed),
                    total_timesteps=selected_timesteps,
                    callback=telemetry_callback,
                )

                model_path = agent.save(
                    model_root / algorithm / f"seed_{seed}"
                )
                history = run_agent_backtest(
                    agent,
                    _build_environment(final_test, environment_config),
                    strategy_name=f"{algorithm}_seed_{seed}",
                )
                history.to_csv(
                    histories_dir / f"{algorithm}_seed_{seed}.csv",
                    index=False,
                )
                rl_histories[algorithm].append(history)

                metrics = calculate_metrics(history)
                metric_row = {
                    "algorithm": algorithm,
                    "seed": int(seed),
                    **metrics,
                }
                seed_metric_rows.append(metric_row)
                refit_rows.append(
                    {
                        "algorithm": algorithm,
                        "seed": int(seed),
                        "training_timesteps": selected_timesteps,
                        "model_path": str(model_path),
                    }
                )
                recorder.record(
                    "frozen_test_seed_result",
                    phase="final_test",
                    algorithm=algorithm,
                    seed=int(seed),
                    timestep=selected_timesteps,
                    metrics=metrics,
                    model_path=model_path,
                )

        write_json(final_dir / "refit_summary.json", refit_rows)
        seed_metrics = pd.DataFrame(seed_metric_rows)
        seed_metrics.to_csv(final_dir / "rl_seed_metrics.csv", index=False)
        aggregate_metrics = aggregate_seed_metrics(seed_metrics)
        aggregate_metrics.to_csv(
            final_dir / "rl_aggregate_metrics.csv",
            index=False,
        )

        baselines = _run_baselines(
            final_test.copy(),
            experiment_config,
            environment_config,
        )
        all_strategy_rows: list[dict[str, Any]] = []
        for strategy_name, history in baselines.items():
            metrics = calculate_metrics(history)
            all_strategy_rows.append(
                {
                    "strategy_name": strategy_name,
                    "algorithm": "baseline",
                    "seed": None,
                    **metrics,
                }
            )
            recorder.record(
                "baseline_result",
                phase="final_test",
                algorithm="baseline",
                strategy_name=strategy_name,
                metrics=metrics,
            )

        for row in seed_metric_rows:
            all_strategy_rows.append(
                {
                    "strategy_name": f"{row['algorithm']}_seed_{row['seed']}",
                    **row,
                }
            )
        pd.DataFrame(all_strategy_rows).to_csv(
            final_dir / "all_strategy_metrics.csv",
            index=False,
        )

        spy_history = baselines["SPY buy and hold"]
        verdict = {
            algorithm: evaluate_outperformance(
                algorithm,
                histories,
                spy_history,
                samples=int(experiment_config["bootstrap_samples"]),
                block_size=int(experiment_config["bootstrap_block_size"]),
                confidence=float(experiment_config["bootstrap_confidence"]),
                seed=int(experiment_config["bootstrap_seed"]),
                requirements=experiment_config.get("outperformance_requirements"),
            )
            for algorithm, histories in rl_histories.items()
        }
        write_json(final_dir / "outperformance_verdict.json", verdict)
        for algorithm, item in verdict.items():
            recorder.record(
                "outperformance_verdict",
                phase="final_test",
                algorithm=algorithm,
                supported=bool(item["supported"]),
                verdict=item,
            )

        plot_histories = dict(baselines)
        for algorithm, histories in rl_histories.items():
            plot_histories[f"{algorithm.upper()} mean across seeds"] = _mean_seed_history(
                histories,
                strategy_name=f"{algorithm}_mean",
            )
        plot_equity_curves(
            plot_histories,
            run_dir / "figures" / "frozen_test_equity.png",
        )
        plot_drawdowns(
            plot_histories,
            run_dir / "figures" / "frozen_test_drawdown.png",
        )

        supported_algorithms = sorted(
            algorithm
            for algorithm, result in verdict.items()
            if result["supported"]
        )
        final_summary = {
            "profile": experiment_config["profile_name"],
            "supported_algorithms": supported_algorithms,
            "any_outperformance_supported": bool(supported_algorithms),
            "claim": (
                "OUTPERFORMANCE CLAIM SUPPORTED"
                if supported_algorithms
                else "OUTPERFORMANCE CLAIM NOT SUPPORTED"
            ),
        }
        write_json(final_dir / "final_summary.json", final_summary)
        recorder.record(
            "run_complete",
            phase="complete",
            final_summary=final_summary,
        )
        replay_manifest = recorder.finalize(replay_complete=True)
        final_summary["replay_manifest"] = replay_manifest
        write_json(final_dir / "final_summary.json", final_summary)
        render_experiment_dashboard(run_dir)

        manifest.update(
            {
                "status": "complete",
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "outperformance_supported_algorithms": supported_algorithms,
                "replay_complete": True,
            }
        )
        write_json(run_dir / "run_manifest.json", manifest)
        return verdict

    except KeyboardInterrupt:
        # Ctrl-C is an intentional interruption, not a failed experiment. Preserve
        # the replay and manifest so the partial run remains inspectable.
        try:
            recorder.record(
                "run_interrupted",
                phase=str(manifest.get("status", "unknown")),
                reason="keyboard_interrupt",
            )
        except Exception:
            pass
        try:
            recorder.finalize(replay_complete=False)
        except Exception:
            pass
        manifest.update(
            {
                "status": "interrupted",
                "interrupted_at_utc": datetime.now(timezone.utc).isoformat(),
                "interrupt_reason": "keyboard_interrupt",
                "replay_complete": False,
            }
        )
        write_json(run_dir / "run_manifest.json", manifest)
        raise

    except Exception as exc:
        try:
            recorder.record(
                "run_failed",
                phase=str(manifest.get("status", "unknown")),
                error_type=type(exc).__name__,
                error_message=str(exc),
            )
        except Exception:
            pass
        try:
            recorder.finalize(replay_complete=False)
        except Exception:
            pass
        manifest.update(
            {
                "status": "failed",
                "failed_at_utc": datetime.now(timezone.utc).isoformat(),
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "replay_complete": False,
            }
        )
        write_json(run_dir / "run_manifest.json", manifest)
        raise
