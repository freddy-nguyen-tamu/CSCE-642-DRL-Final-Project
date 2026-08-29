from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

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
from rl_trading.training.trainer import (
    train_agent,
    train_with_validation,
)
from rl_trading.utils.paths import (
    CONFIG_DIR,
    DATA_DIR,
    MODELS_DIR,
    RESULTS_DIR,
)


BASELINE_RUNNERS = {
    "buy_and_hold": (
        "SPY buy and hold",
        run_buy_and_hold,
    ),
    "equal_weight": (
        "equal weight",
        run_equal_weight,
    ),
    "momentum": (
        "momentum",
        run_momentum,
    ),
    "mean_variance": (
        "mean variance",
        run_mean_variance,
    ),
    "risk_parity": (
        "risk parity",
        run_risk_parity,
    ),
}


def _read_dataset(name: str) -> pd.DataFrame:
    path = (
        DATA_DIR
        / "processed"
        / "research"
        / f"{name}.csv"
    )
    if not path.exists():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        parse_dates=["timestamp"],
    )


def _build_environment(
    frame: pd.DataFrame,
    config: dict,
) -> PortfolioEnv:
    return PortfolioEnv(
        frame,
        config,
    )


def _mean_seed_history(
    histories: list[pd.DataFrame],
    *,
    strategy_name: str,
) -> pd.DataFrame:
    if not histories:
        raise ValueError("histories must not be empty")

    normalized = []
    expected_timestamps = None
    for history in histories:
        frame = history[
            [
                "timestamp",
                "portfolio_value",
            ]
        ].copy()
        frame["timestamp"] = pd.to_datetime(
            frame["timestamp"],
            errors="coerce",
        )
        frame = frame.sort_values(
            "timestamp",
            kind="stable",
        ).reset_index(drop=True)
        timestamps = tuple(frame["timestamp"])

        if expected_timestamps is None:
            expected_timestamps = timestamps
        elif timestamps != expected_timestamps:
            raise ValueError(
                "Seed histories must use identical timestamps"
            )

        normalized.append(
            frame["portfolio_value"].to_numpy(dtype=float)
        )

    values = np.vstack(normalized).mean(axis=0)
    return pd.DataFrame(
        {
            "timestamp": list(expected_timestamps),
            "portfolio_value": values,
            "strategy_name": strategy_name,
        }
    )


def _run_baselines(
    test: pd.DataFrame,
    experiment_config: dict,
    environment_config: dict,
) -> dict[str, pd.DataFrame]:
    baseline_kwargs = {
        "initial_cash": environment_config["initial_cash"],
        "transaction_cost_rate": environment_config[
            "transaction_cost_rate"
        ],
        "slippage_rate": environment_config["slippage_rate"],
        "benchmark_symbol": environment_config["benchmark_symbol"],
    }

    results = {}
    for baseline_key in experiment_config["baselines"]:
        if baseline_key not in BASELINE_RUNNERS:
            raise ValueError(
                f"Unknown baseline: {baseline_key}"
            )
        display_name, runner = BASELINE_RUNNERS[baseline_key]
        results[display_name] = runner(
            test,
            **baseline_kwargs,
        )

    required_spy_name = "SPY buy and hold"
    if required_spy_name not in results:
        raise ValueError(
            "buy_and_hold must remain configured for the SPY benchmark"
        )

    return results


def run_full_experiment(
    run_id: str,
) -> dict[str, dict[str, object]]:
    """Run development, freeze selection, refit, and open test only last."""
    run_id = validate_run_id(run_id)

    experiment_config = load_yaml(
        CONFIG_DIR / "experiment.yaml"
    )
    environment_config = load_yaml(
        CONFIG_DIR / "environment.yaml"
    )

    run_dir = RESULTS_DIR / "experiments" / run_id
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(
            f"Experiment run already exists and will not be overwritten: {run_dir}"
        )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    model_root = MODELS_DIR / "best" / run_id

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

    manifest = {
        "run_id": run_id,
        "started_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "status": "development_training",
        "selection_frozen": False,
        "test_data_loaded": False,
    }
    write_json(
        run_dir / "run_manifest.json",
        manifest,
    )

    development_train = _read_dataset(
        "development_train"
    )
    development_validation = _read_dataset(
        "development_validation"
    )
    final_pretest = _read_dataset(
        "final_pretest"
    )

    development_rows = []
    validation_curves: dict[str, pd.DataFrame] = {}

    for algorithm in experiment_config["agents"]:
        algorithm_config = load_yaml(
            CONFIG_DIR / f"{algorithm}.yaml"
        )

        for seed in experiment_config["seeds"]:
            agent = create_agent(
                algorithm,
                algorithm_config,
            )
            output_dir = (
                run_dir
                / "development"
                / algorithm
                / f"seed_{seed}"
            )

            metadata = train_with_validation(
                agent,
                _build_environment(
                    development_train,
                    environment_config,
                ),
                lambda frame=development_validation: _build_environment(
                    frame,
                    environment_config,
                ),
                int(seed),
                max_timesteps=int(
                    experiment_config[
                        "max_training_timesteps"
                    ]
                ),
                eval_freq=int(
                    experiment_config[
                        "validation_eval_freq"
                    ]
                ),
                min_timesteps=int(
                    experiment_config[
                        "validation_min_timesteps"
                    ]
                ),
                patience_evals=int(
                    experiment_config[
                        "validation_patience_evals"
                    ]
                ),
                min_improvement=float(
                    experiment_config[
                        "validation_min_sharpe_improvement"
                    ]
                ),
                output_dir=output_dir,
            )

            row = {
                "algorithm": algorithm,
                **metadata,
            }
            development_rows.append(row)
            validation_curves[
                f"{algorithm.upper()} seed {seed}"
            ] = pd.read_csv(
                output_dir / "validation_curve.csv"
            )

    development_frame = pd.DataFrame(
        development_rows
    )
    development_dir = run_dir / "development"
    development_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    development_frame.to_csv(
        development_dir / "development_summary.csv",
        index=False,
    )
    write_json(
        development_dir / "development_summary.json",
        development_rows,
    )

    algorithm_timesteps: dict[str, int] = {}
    for algorithm, group in development_frame.groupby(
        "algorithm",
        sort=True,
    ):
        best_steps = pd.to_numeric(
            group["best_validation_timestep"],
            errors="raise",
        ).to_numpy(dtype=int)
        if len(best_steps) != len(experiment_config["seeds"]):
            raise RuntimeError(
                f"Incomplete development seeds for {algorithm}"
            )
        algorithm_timesteps[algorithm] = int(
            np.median(best_steps)
        )

    selection_plan = {
        "frozen": True,
        "test_data_used_for_selection": False,
        "selection_metric": "validation_sharpe_ratio",
        "selection_rule": (
            "median best validation timestep across configured seeds"
        ),
        "development_train_end": experiment_config["train_end"],
        "validation_start": experiment_config["validation_start"],
        "validation_end": experiment_config["validation_end"],
        "algorithm_timesteps": algorithm_timesteps,
    }
    write_json(
        run_dir / "selection_plan.json",
        selection_plan,
    )

    plot_validation_curves(
        validation_curves,
        run_dir / "figures" / "validation_curves.png",
    )

    manifest.update(
        {
            "status": "selection_frozen",
            "selection_frozen": True,
        }
    )
    write_json(
        run_dir / "run_manifest.json",
        manifest,
    )

    # Protocol boundary: the frozen test is intentionally opened only after
    # selection_plan.json exists and no further tuning decisions are allowed.
    final_test = _read_dataset("final_test")
    manifest.update(
        {
            "status": "final_refit_and_test",
            "test_data_loaded": True,
        }
    )
    write_json(
        run_dir / "run_manifest.json",
        manifest,
    )

    final_dir = run_dir / "final"
    histories_dir = final_dir / "histories"
    histories_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    seed_metric_rows = []
    refit_rows = []
    rl_histories: dict[str, list[pd.DataFrame]] = {}

    for algorithm in experiment_config["agents"]:
        algorithm_config = load_yaml(
            CONFIG_DIR / f"{algorithm}.yaml"
        )
        rl_histories[algorithm] = []
        selected_timesteps = int(
            selection_plan["algorithm_timesteps"][algorithm]
        )

        for seed in experiment_config["seeds"]:
            agent = create_agent(
                algorithm,
                algorithm_config,
            )
            train_agent(
                agent,
                _build_environment(
                    final_pretest,
                    environment_config,
                ),
                int(seed),
                total_timesteps=selected_timesteps,
            )

            model_path = agent.save(
                model_root
                / algorithm
                / f"seed_{seed}"
            )

            history = run_agent_backtest(
                agent,
                _build_environment(
                    final_test,
                    environment_config,
                ),
                strategy_name=f"{algorithm}_seed_{seed}",
            )
            history.to_csv(
                histories_dir
                / f"{algorithm}_seed_{seed}.csv",
                index=False,
            )
            rl_histories[algorithm].append(history)

            seed_metric_rows.append(
                {
                    "algorithm": algorithm,
                    "seed": int(seed),
                    **calculate_metrics(history),
                }
            )
            refit_rows.append(
                {
                    "algorithm": algorithm,
                    "seed": int(seed),
                    "training_timesteps": selected_timesteps,
                    "model_path": str(model_path),
                }
            )

    write_json(
        final_dir / "refit_summary.json",
        refit_rows,
    )

    seed_metrics = pd.DataFrame(
        seed_metric_rows
    )
    seed_metrics.to_csv(
        final_dir / "rl_seed_metrics.csv",
        index=False,
    )
    aggregate_metrics = aggregate_seed_metrics(
        seed_metrics
    )
    aggregate_metrics.to_csv(
        final_dir / "rl_aggregate_metrics.csv",
        index=False,
    )

    baselines = _run_baselines(
        final_test.copy(),
        experiment_config,
        environment_config,
    )

    all_strategy_rows = []
    for strategy_name, history in baselines.items():
        all_strategy_rows.append(
            {
                "strategy_name": strategy_name,
                "algorithm": "baseline",
                "seed": None,
                **calculate_metrics(history),
            }
        )

    for row in seed_metric_rows:
        all_strategy_rows.append(
            {
                "strategy_name": (
                    f"{row['algorithm']}_seed_{row['seed']}"
                ),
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
            samples=int(
                experiment_config["bootstrap_samples"]
            ),
            block_size=int(
                experiment_config["bootstrap_block_size"]
            ),
            confidence=float(
                experiment_config["bootstrap_confidence"]
            ),
            seed=int(experiment_config["bootstrap_seed"]),
            requirements=experiment_config.get(
                "outperformance_requirements"
            ),
        )
        for algorithm, histories in rl_histories.items()
    }
    write_json(
        final_dir / "outperformance_verdict.json",
        verdict,
    )

    plot_histories = dict(baselines)
    for algorithm, histories in rl_histories.items():
        plot_histories[
            f"{algorithm.upper()} mean across seeds"
        ] = _mean_seed_history(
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
    render_experiment_dashboard(run_dir)

    supported_algorithms = sorted(
        algorithm
        for algorithm, result in verdict.items()
        if result["supported"]
    )
    final_summary = {
        "supported_algorithms": supported_algorithms,
        "any_outperformance_supported": bool(
            supported_algorithms
        ),
        "claim": (
            "OUTPERFORMANCE CLAIM SUPPORTED"
            if supported_algorithms
            else "OUTPERFORMANCE CLAIM NOT SUPPORTED"
        ),
    }
    write_json(
        final_dir / "final_summary.json",
        final_summary,
    )

    manifest.update(
        {
            "status": "complete",
            "completed_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "outperformance_supported_algorithms": (
                supported_algorithms
            ),
        }
    )
    write_json(
        run_dir / "run_manifest.json",
        manifest,
    )

    return verdict
