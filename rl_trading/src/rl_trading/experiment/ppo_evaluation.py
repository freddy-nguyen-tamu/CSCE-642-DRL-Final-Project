from __future__ import annotations

import fcntl
import hashlib
import json
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from rl_trading.agents.ppo_agent import PPOAgent
from rl_trading.baselines.buy_and_hold import run_buy_and_hold
from rl_trading.baselines.equal_weight import run_equal_weight
from rl_trading.baselines.mean_variance import run_mean_variance
from rl_trading.baselines.momentum import run_momentum
from rl_trading.baselines.risk_parity import run_risk_parity
from rl_trading.environments.portfolio_env import PortfolioEnv
from rl_trading.evaluation.backtest import run_agent_backtest
from rl_trading.evaluation.metrics import calculate_metrics
from rl_trading.evaluation.statistics import aggregate_seed_metrics, evaluate_outperformance
from rl_trading.experiment.artifacts import write_json
from rl_trading.experiment.ppo_refit import load_frozen_study, sha256_file
from rl_trading.experiment.ppo_validation import _git_provenance


_SCENARIOS = ("zero", "base", "double")
_BASELINES = {
    "buy_and_hold": run_buy_and_hold,
    "equal_weight": run_equal_weight,
    "momentum": run_momentum,
    "mean_variance": run_mean_variance,
    "risk_parity": run_risk_parity,
}
HoldoutAcquirer = Callable[[dict, dict[str, Path], Path], None]
HoldoutPreparer = Callable[[dict, dict[str, Path], Path], pd.DataFrame]


def _hash_files(directory: Path) -> dict[str, str]:
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Evaluation artifacts must be regular files: {path}")
        if path.is_file():
            files[path.relative_to(directory).as_posix()] = sha256_file(path)
    return files


def _write_atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    write_json(temporary, value)
    temporary.replace(path)


def _validated_holdout(
    frame: pd.DataFrame, data_dir: Path, protocol: dict, pretest_market: Path
) -> tuple[pd.DataFrame, pd.DatetimeIndex, pd.DataFrame]:
    calendar = pd.read_csv(data_dir / "holdout_calendar.csv")
    sessions = pd.DatetimeIndex(pd.to_datetime(calendar["date"], errors="raise"))
    if (
        sessions.hasnans
        or sessions.has_duplicates
        or not sessions.is_monotonic_increasing
        or not sessions.equals(sessions.normalize())
        or not sessions.to_series().between(protocol["test_start"], protocol["test_end"]).all()
        or len(sessions) < max(2, protocol["bootstrap"]["block_size"])
    ):
        raise ValueError("Expected holdout calendar is invalid for the frozen protocol")

    anchor = pd.Timestamp(protocol["pretest_end"])
    if anchor >= sessions[0]:
        raise ValueError("Pretest anchor must precede the first holdout session")
    dates = sessions.insert(0, anchor)
    symbols = sorted(protocol["symbols"])
    expected_grid = pd.MultiIndex.from_product([dates, symbols])
    actual_grid = pd.MultiIndex.from_frame(frame[["timestamp", "symbol"]]).sort_values()
    if not actual_grid.equals(expected_grid):
        raise ValueError("Scored data must match every anchor and holdout session/ETF pair")

    prices = ["open", "close"]
    features = protocol["environment"]["feature_columns"]
    if not np.isfinite(frame[prices + features].to_numpy(dtype=float)).all():
        raise ValueError("Scored prices and features must be finite")
    if (frame[prices] <= 0).any().any():
        raise ValueError("Scored prices must be positive")

    pretest = pd.read_csv(pretest_market, parse_dates=["timestamp"])
    anchor_prices = frame.loc[frame["timestamp"].eq(anchor)].set_index("symbol")[prices]
    pretest_prices = pretest.loc[pretest["timestamp"].eq(anchor)].set_index("symbol")[prices]
    if (
        sorted(pretest_prices.index) != symbols
        or not np.allclose(
            pretest_prices.loc[symbols], anchor_prices.loc[symbols], rtol=1e-12, atol=0
        )
    ):
        raise ValueError("Scored anchor prices do not match the frozen pretest market")

    warmup = pretest.loc[pretest["timestamp"] < anchor].pivot(
        index="timestamp", columns="symbol", values="close"
    ).sort_index().reindex(columns=symbols).tail(60)
    if len(warmup) != 60 or not np.isfinite(warmup.to_numpy(dtype=float)).all():
        raise ValueError("Frozen pretest market must contain 60 complete warm-up closes")
    return frame, dates, warmup


def _save_history(
    directory: Path, history: pd.DataFrame, dates: pd.DatetimeIndex, name: str
) -> dict:
    if not pd.DatetimeIndex(history["timestamp"]).equals(dates):
        raise ValueError(f"Evaluation history has unexpected dates: {name}")
    metrics = calculate_metrics(history)
    history.to_csv(directory / f"{name}.csv", index=False)
    return metrics


def _export_results(
    attempt: Path,
    run_dir: Path,
    frozen: dict,
    frame: pd.DataFrame,
    dates: pd.DatetimeIndex,
    warmup: pd.DataFrame,
) -> None:
    protocol = frozen["protocol"]
    environment = protocol["environment"]
    conditions = protocol["conditions"]
    seeds = protocol["seeds"]
    checkpoint_paths = {
        (row["condition"], row["seed"]): run_dir / row["path"]
        for row in frozen["checkpoints"]
    }
    histories = attempt / "histories"
    histories.mkdir()
    metric_rows = []
    excess_rows = []
    comparisons = []

    for scenario in _SCENARIOS:
        rates = protocol["costs"][scenario]
        baseline_kwargs = {
            "initial_cash": environment["initial_cash"],
            "benchmark_symbol": environment["benchmark_symbol"],
            **rates,
        }
        baseline_histories = {}
        for name, runner in _BASELINES.items():
            kwargs = {**baseline_kwargs, **protocol["baselines"][name]}
            if name in {"momentum", "mean_variance", "risk_parity"}:
                kwargs["warmup_closes"] = warmup
            history = runner(frame, **kwargs)
            baseline_histories[name] = history
            metrics = _save_history(histories, history, dates, f"{scenario}_{name}")
            metric_rows.append({"scenario": scenario, "strategy": name, "seed": None, **metrics})

        spy = baseline_histories["buy_and_hold"]
        spy_returns = spy["portfolio_value"].pct_change(fill_method=None).iloc[1:].to_numpy()
        for condition, penalties in conditions.items():
            seed_histories = []
            seed_metrics = []
            config = {**environment, **penalties, **rates}
            for seed in seeds:
                agent = PPOAgent(protocol["ppo"]).load(checkpoint_paths[condition, seed])
                history = run_agent_backtest(
                    agent, PortfolioEnv(frame, config), strategy_name=condition
                )
                metrics = _save_history(
                    histories, history, dates, f"{scenario}_{condition}_seed_{seed}"
                )
                seed_histories.append(history)
                seed_metrics.append(metrics)
                metric_rows.append({
                    "scenario": scenario, "strategy": condition, "seed": seed, **metrics
                })

            comparison = evaluate_outperformance(
                condition, seed_histories, spy, **protocol["bootstrap"]
            )
            finite_sharpes = all(math.isfinite(row["sharpe_ratio"]) for row in seed_metrics)
            checks = {
                **comparison["checks"],
                "positive_mean_total_return": comparison["mean_rl_total_return"] > 0,
                "all_seed_sharpes_finite": finite_sharpes,
            }
            comparisons.append({
                "scenario": scenario,
                "condition": condition,
                "supported": all(checks.values()),
                "seed_count": comparison["seed_count"],
                **checks,
                "mean_total_return": comparison["mean_rl_total_return"],
                "spy_total_return": comparison["spy_total_return"],
                "mean_sharpe": comparison["mean_rl_sharpe"] if finite_sharpes else None,
                "spy_sharpe": comparison["spy_sharpe"],
                **comparison["daily_excess_return_bootstrap"],
            })
            seed_returns = np.vstack([
                history["portfolio_value"].pct_change(fill_method=None).iloc[1:].to_numpy()
                for history in seed_histories
            ])
            mean_returns = seed_returns.mean(axis=0)
            excess_rows.append(pd.DataFrame({
                "scenario": scenario,
                "condition": condition,
                "timestamp": dates[1:],
                "mean_seed_return": mean_returns,
                "spy_return": spy_returns,
                "excess_return": mean_returns - spy_returns,
            }))

    metrics = pd.DataFrame(metric_rows)
    metrics["seed"] = metrics["seed"].astype("Int64")
    metrics.to_csv(attempt / "metrics.csv", index=False)
    ppo_metrics = metrics.loc[metrics["seed"].notna()]
    aggregate = []
    for scenario, group in ppo_metrics.groupby("scenario", sort=False):
        statistics = aggregate_seed_metrics(
            group.drop(columns="scenario").rename(columns={"strategy": "algorithm"})
        ).rename(columns={"algorithm": "condition"})
        statistics.insert(0, "scenario", scenario)
        aggregate.append(statistics)
    pd.concat(aggregate).to_csv(attempt / "ppo_aggregate.csv", index=False)

    paired_metrics = ["total_return", "sharpe_ratio", "maximum_drawdown", "turnover"]
    reference = ppo_metrics.loc[
        ppo_metrics["strategy"].eq("return_only"), ["scenario", "seed", *paired_metrics]
    ]
    reward_effects = ppo_metrics.loc[
        ~ppo_metrics["strategy"].eq("return_only"), ["scenario", "strategy", "seed", *paired_metrics]
    ].merge(reference, on=["scenario", "seed"], suffixes=("", "_return_only"), validate="many_to_one")
    for key in paired_metrics:
        reward_effects[f"{key}_delta"] = reward_effects[key] - reward_effects[f"{key}_return_only"]
    reward_effects.to_csv(attempt / "reward_comparisons.csv", index=False)

    cost_metrics = ["total_return", "sharpe_ratio", "turnover", "transaction_costs"]
    # Keep baseline rows in the pivot, where a blank seed means no fitted model.
    sensitivity = metrics.assign(seed=metrics["seed"].astype("string").fillna("")).pivot(
        index=["strategy", "seed"], columns="scenario", values=cost_metrics
    )
    sensitivity.columns = [f"{metric}_{scenario}" for metric, scenario in sensitivity.columns]
    for metric in cost_metrics:
        for scenario in ("zero", "double"):
            sensitivity[f"{metric}_{scenario}_minus_base"] = (
                sensitivity[f"{metric}_{scenario}"] - sensitivity[f"{metric}_base"]
            )
    sensitivity.to_csv(attempt / "cost_sensitivity.csv")

    pd.DataFrame(comparisons).to_csv(attempt / "spy_comparisons.csv", index=False)
    pd.concat(excess_rows, ignore_index=True).to_csv(attempt / "paired_returns.csv", index=False)
    primary = next(
        row for row in comparisons
        if row["scenario"] == protocol["primary_scenario"]
        and row["condition"] == protocol["primary_condition"]
    )
    write_json(attempt / "verdict.json", primary)


def evaluate_final_ppo(
    run_dir: Path,
    acquire_holdout: HoldoutAcquirer,
    prepare_holdout: HoldoutPreparer,
    *,
    resume: bool = False,
) -> Path:
    """Score the sealed protocol once, resuming only from already pinned data."""
    run_dir = Path(run_dir)
    frozen, files = load_frozen_study(run_dir)
    run_dir = run_dir.resolve()
    seal_path = run_dir / "freeze_manifest.json"
    seal_bytes = seal_path.read_bytes()
    if json.loads(seal_bytes) != frozen:
        raise ValueError("Frozen study changed during verification")
    seal = hashlib.sha256(seal_bytes).hexdigest()
    provenance = _git_provenance()
    if any(frozen["provenance"][key] != value for key, value in provenance.items()):
        raise ValueError("Evaluation code revision or worktree state differs from the refit")

    results = run_dir / "final_evaluation"
    if results.is_symlink() or (results / ".lock").is_symlink():
        raise ValueError("Final evaluation paths cannot be symlinks")
    results.mkdir(exist_ok=True)
    # The kernel releases this claim if evaluation is interrupted or the process dies.
    with (results / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Final PPO evaluation is already running") from exc

        attempts = sorted(results.glob("attempt_*"))
        attempt_records = []
        for previous in attempts:
            previous_manifest = previous / "attempt_manifest.json"
            if previous.is_symlink() or previous_manifest.is_symlink():
                raise ValueError("Evaluation attempt paths cannot be symlinks")
            previous_record = (
                json.loads(previous_manifest.read_text(encoding="utf-8"))
                if previous_manifest.exists()
                else {}
            )
            if previous_record.get("status") == "complete":
                raise FileExistsError(f"Final PPO evaluation already completed: {previous}")
            attempt_records.append(previous_record)
        if bool(attempts) != resume:
            raise ValueError("Use resume only for an existing incomplete evaluation")

        if resume:
            data_dir = attempts[0] / "data"
            pinned_path = data_dir / "pinned_inputs.json"
            if data_dir.is_symlink() or not pinned_path.is_file():
                raise ValueError("Cannot resume an evaluation without pinned holdout inputs")
            actual_hashes = _hash_files(data_dir)
            pinned_digest = actual_hashes.pop("pinned_inputs.json")
            pinned = json.loads(pinned_path.read_text(encoding="utf-8"))
            if (
                attempt_records[0].get("freeze_sha256") != seal
                or attempt_records[0].get("inputs_sha256", pinned_digest) != pinned_digest
                or pinned != {"freeze_sha256": seal, "files": actual_hashes}
            ):
                raise ValueError("Cannot resume after frozen study or holdout inputs change")

        attempt = results / f"attempt_{len(attempts) + 1:03d}"
        attempt.mkdir()
        record_path = attempt / "attempt_manifest.json"
        record = {**provenance, "freeze_sha256": seal, "status": "running", "resumed": resume}
        _write_atomic_json(record_path, record)

        try:
            if not resume:
                data_dir = attempt / "data"
                data_dir.mkdir()
                acquire_holdout(frozen, files, data_dir)
                pinned_path = data_dir / "pinned_inputs.json"
                _write_atomic_json(
                    pinned_path, {"freeze_sha256": seal, "files": _hash_files(data_dir)}
                )
            record.update(
                inputs=str(pinned_path.relative_to(results)),
                inputs_sha256=sha256_file(pinned_path),
            )
            _write_atomic_json(record_path, record)

            frame = prepare_holdout(frozen, files, data_dir)
            frame, dates, warmup = _validated_holdout(
                frame, data_dir, frozen["protocol"], files["pretest_market"]
            )
            frame.to_csv(attempt / "scored_frame.csv", index=False)
            _export_results(attempt, run_dir, frozen, frame, dates, warmup)

            # Check all sealed and acquired files again before marking outputs complete.
            load_frozen_study(run_dir)
            actual_hashes = _hash_files(data_dir)
            pinned_digest = actual_hashes.pop("pinned_inputs.json")
            if (
                sha256_file(seal_path) != seal
                or pinned_digest != record["inputs_sha256"]
                or actual_hashes != json.loads(pinned_path.read_text(encoding="utf-8"))["files"]
            ):
                raise ValueError("Frozen study or acquired holdout changed during evaluation")
            output_hashes = {
                name: digest for name, digest in _hash_files(attempt).items()
                if not name.startswith("data/") and name != record_path.name
            }
            record.update(
                status="complete",
                histories=len(list((attempt / "histories").glob("*.csv"))),
                outputs=output_hashes,
            )
            _write_atomic_json(record_path, record)
        except (Exception, KeyboardInterrupt) as exc:
            record.update(
                status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                error_type=type(exc).__name__,
            )
            _write_atomic_json(record_path, record)
            raise

    return attempt
