from __future__ import annotations

import hashlib
import json
import platform
from importlib.metadata import distributions
from itertools import product
from math import ceil
from pathlib import Path

import pandas as pd

from rl_trading.agents.factory import create_agent
from rl_trading.data.dataset import _prepare_features
from rl_trading.environments.portfolio_env import PortfolioEnv
from rl_trading.experiment.artifacts import validate_run_id, write_json
from rl_trading.experiment.ppo_validation import REWARD_CONDITIONS, _git_provenance
from rl_trading.features.scaling import FeatureStandardizer
from rl_trading.training.trainer import train_agent
from rl_trading.utils.runtime import configure_training_runtime


_MANIFEST_NAME = "freeze_manifest.json"
_VALIDATION_RUN_ID = "ppo-dev-sip-001"
_VALIDATION_REVISION = "100271214bcd898b04e02bb1ee2805aa88b59650"
_SEEDS = [7, 42, 100]
_REQUESTED_STEPS = 120_000
_CPU_THREADS = 4
_MACRO_SERIES = ["DFF", "DGS10", "UNRATE", "CPIAUCSL", "INDPRO"]
_MACRO_RELEASE_LAG = 1
_PRETEST_SESSIONS = 2_264
_VALIDATION_SESSIONS = 502
_TRAIN_FEATURE_SESSIONS = 1_563
_PRETEST_START = "2016-01-01"
_PRETEST_END = "2024-12-31"
_TEST_START = "2025-01-01"
_TEST_END = "2026-08-31"
_VALIDATION_START = "2023-01-01"
_BASELINES = {
    "buy_and_hold": {},
    "equal_weight": {},
    "momentum": {"lookback": 20, "top_k": 1},
    "mean_variance": {"lookback": 60, "risk_aversion": 5.0},
    "risk_parity": {"lookback": 60},
}
_BOOTSTRAP = {"samples": 2_000, "block_size": 20, "confidence": 0.95, "seed": 2026}
_RAW_INPUTS = {
    "pretest_market": "raw/market/market.csv",
    "pretest_macro": "raw/macro/macro.csv",
    "pretest_macro_releases": "raw/macro/macro_initial_releases.csv",
    "pretest_calendar": "raw/market/alpaca_trading_calendar.json",
}
# This refit is bound to the inspected SIP snapshot used by the validation run.
_RAW_INPUT_SHA256 = {
    "pretest_market": "e7d163c8d1a3f6efd44b03fdfe46f7ab2fc666e65795b5d8cc50fa415bb5c5a1",
    "pretest_macro": "0b4c14a354ba8109fc7f5815660e9084e639fa04a6b87192fb058e4a364b3c60",
    "pretest_macro_releases": "2145a0136547a8ca583cbc95872080b21dd4f4e67554379f52bad61ce479c06d",
    "pretest_calendar": "b2c2d55ec8f4a4a523c408d3c36c3c6ed0e369bdc3f26b9fc1417f02f90b4a53",
}
_FROZEN_FILES = {
    **_RAW_INPUTS,
    "pretest_scaler": "pretest_scaler.json",
    "protocol": "protocol.json",
    "validation_manifest": "validation/manifest.json",
    "validation_summary": "validation/validation_summary.csv",
}
_VALIDATION_SHA256 = {
    "validation_manifest": "a25a4b4cbcf68443dcd442affe82e0cd4be1882b13c4beaae4b4419bff85c46c",
    "validation_summary": "22c925a1470ff9d4a4e003efe18488da76f08718d446e859d2d01d632fe52cee",
}
_PROTOCOL_KEYS = {
    "pretest_start", "pretest_end", "test_start", "test_end", "feed", "adjustment",
    "macro_series", "macro_release_lag_business_days", "symbols", "seeds", "conditions",
    "requested_steps", "environment", "ppo", "costs", "baselines", "bootstrap",
    "primary_condition", "primary_scenario",
}


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _local_file(root: Path, name: str) -> Path:
    relative = Path(name)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError(f"Expected a file relative to the run directory: {name!r}")
    path = root
    for part in relative.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError(f"Symlinks are not supported in study paths: {name!r}")
    if not path.is_file():
        raise ValueError(f"Missing study file: {path}")
    return path


def _verified_file(root: Path, name: str, expected_sha256: str) -> Path:
    path = _local_file(root, name)
    if sha256_file(path) != expected_sha256:
        raise ValueError(f"Study file SHA-256 mismatch: {path}")
    return path


def _copy_input(source: Path, destination: Path, expected_sha256: str) -> None:
    # Hash the bytes being copied so the refit sees exactly the verified snapshot.
    payload = source.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError(f"Study input SHA-256 mismatch: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)


def _validation_inputs(validation_run: Path) -> tuple[dict, Path, dict[str, Path]]:
    if validation_run.is_symlink() or validation_run.name != _VALIDATION_RUN_ID:
        raise ValueError(f"Expected the {_VALIDATION_RUN_ID} validation run directory")
    paths = {
        key: _verified_file(validation_run, Path(_FROZEN_FILES[key]).name, digest)
        for key, digest in _VALIDATION_SHA256.items()
    }
    validation = json.loads(paths["validation_manifest"].read_text(encoding="utf-8"))
    expected_pairs = set(product(REWARD_CONDITIONS, _SEEDS))
    if (
        validation["run_id"] != _VALIDATION_RUN_ID
        or validation["stage"] != "validation"
        or validation["status"] != "complete"
        or validation["profile"] != "laptop"
        or validation["git_revision"] != _VALIDATION_REVISION
        or validation["git_worktree_dirty"] is not False
        or validation["seeds"] != _SEEDS
        or validation["conditions"] != REWARD_CONDITIONS
        or validation["completed_fits"] != len(expected_pairs)
    ):
        raise ValueError("Validation manifest does not match the accepted SIP study")
    dataset_dir = Path(validation["dataset_dir"])
    if dataset_dir.is_symlink():
        raise ValueError("The validation dataset directory cannot be a symlink")
    summary = pd.read_csv(paths["validation_summary"])
    pairs = list(zip(summary["condition"], summary["seed"], strict=True))
    if set(pairs) != expected_pairs or len(pairs) != len(expected_pairs):
        raise ValueError("Validation summary does not contain all distinct condition/seed pairs")
    for row in summary.itertuples(index=False):
        if (
            row.turnover_penalty != REWARD_CONDITIONS[row.condition]["turnover_penalty"]
            or row.drawdown_penalty != REWARD_CONDITIONS[row.condition]["drawdown_penalty"]
        ):
            raise ValueError(f"Validation reward settings differ for {row.condition}")
        _verified_file(validation_run, row.checkpoint, row.checkpoint_sha256)

    dataset_manifest = json.loads(
        _local_file(dataset_dir, "dataset_manifest.json").read_text(encoding="utf-8")
    )
    environment = validation["config"]["environment"]
    if (
        dataset_manifest["source"]["market_feed"] != "sip"
        or dataset_manifest["source"]["market_adjustment"] != "all"
        or dataset_manifest["validation_cutoff"] != _PRETEST_END
        or dataset_manifest["symbols"] != validation["config"]["symbols"]
        or dataset_manifest["feature_columns"] != environment["feature_columns"]
        or dataset_manifest["benchmark_symbol"] != environment["benchmark_symbol"]
    ):
        raise ValueError("Validation dataset source or feature metadata differs from the SIP study")
    splits = dataset_manifest.get("splits")
    if not isinstance(splits, dict) or not {"train", "validation"}.issubset(splits):
        raise ValueError(
            "Development dataset lacks the cryptographic train/validation split metadata "
            "required by the frozen SIP study; regenerate it with the updated preparer"
        )
    coverage = (("train", _TRAIN_FEATURE_SESSIONS), ("validation", _VALIDATION_SESSIONS))
    for name, sessions in coverage:
        split = f"development_{name}"
        evidence = validation["inputs"][split]
        metadata = splits[name]
        if (
            evidence["file"] != f"{split}.csv"
            or evidence["sha256"] != metadata["sha256"]
            or evidence["sessions"] != sessions
            or metadata["sessions"] != sessions
            or evidence["start"] != metadata["first"]
            or evidence["end"] != metadata["last"]
        ):
            raise ValueError(f"Validation dataset evidence differs for {split}")
        _verified_file(dataset_dir, evidence["file"], evidence["sha256"])
    return validation, dataset_dir, paths


def _costs(environment: dict) -> dict:
    return {
        name: {
            field: factor * environment[field]
            for field in ("transaction_cost_rate", "slippage_rate")
        }
        for name, factor in (("zero", 0), ("base", 1), ("double", 2))
    }


def _protocol(validation: dict) -> dict:
    config = validation["config"]
    return {
        "pretest_start": _PRETEST_START,
        "pretest_end": _PRETEST_END,
        "test_start": _TEST_START,
        "test_end": _TEST_END,
        "feed": "sip",
        "adjustment": "all",
        "macro_series": _MACRO_SERIES,
        "macro_release_lag_business_days": _MACRO_RELEASE_LAG,
        "symbols": config["symbols"],
        "seeds": _SEEDS,
        "conditions": REWARD_CONDITIONS,
        "requested_steps": _REQUESTED_STEPS,
        "environment": config["environment"],
        "ppo": config["ppo"],
        "costs": _costs(config["environment"]),
        "baselines": _BASELINES,
        "bootstrap": _BOOTSTRAP,
        "primary_condition": "turnover_only",
        "primary_scenario": "base",
    }


def _prepare_refit_frame(files: dict[str, Path], protocol: dict) -> pd.DataFrame:
    start = protocol["pretest_start"]
    end = protocol["pretest_end"]
    calendar_rows = json.loads(files["pretest_calendar"].read_text(encoding="utf-8"))
    calendar = pd.DatetimeIndex([entry["date"] for entry in calendar_rows])
    if (
        len(calendar) != _PRETEST_SESSIONS
        or not calendar.is_unique
        or not calendar.is_monotonic_increasing
        or not pd.Series(calendar).between(start, end).all()
    ):
        raise ValueError("Pretest calendar coverage differs from the accepted SIP snapshot")
    market = pd.read_csv(files["pretest_market"], parse_dates=["timestamp"])
    actual = pd.MultiIndex.from_frame(market[["timestamp", "symbol"]])
    expected = pd.MultiIndex.from_product([calendar, protocol["symbols"]])
    if not actual.is_unique or not actual.sort_values().equals(expected.sort_values()):
        raise ValueError("Pretest market must contain one bar per calendar session and symbol")

    macro = pd.read_csv(files["pretest_macro"], parse_dates=["available_at"])
    if macro["available_at"].isna().any():
        raise ValueError("Pretest macro snapshot has invalid availability dates")
    # The snapshot can contain releases whose lag puts their availability after cutoff.
    macro = macro.loc[macro["available_at"] <= pd.Timestamp(end)]
    environment = protocol["environment"]
    _, usable, _ = _prepare_features(
        market,
        macro,
        feature_columns=environment["feature_columns"],
        benchmark_symbol=environment["benchmark_symbol"],
    )
    sessions = pd.DatetimeIndex(usable["timestamp"].unique())
    expected_usable = calendar[-(_TRAIN_FEATURE_SESSIONS + _VALIDATION_SESSIONS):]
    validation_sessions = (sessions >= _VALIDATION_START).sum()
    if not sessions.equals(expected_usable) or validation_sessions != _VALIDATION_SESSIONS:
        raise ValueError("Refit feature coverage differs from the accepted development splits")
    return usable


def _refit_steps(protocol: dict) -> int:
    # A single-vector PPO run completes its last rollout even if it exceeds the request.
    rollout = protocol["ppo"]["n_steps"]
    return ceil(protocol["requested_steps"] / rollout) * rollout


def refit_final_ppo(validation_run: Path, run_dir: Path) -> Path:
    """Refit the four PPO rewards with a shared budget using only the saved pretest data."""
    run_id = validate_run_id(run_dir.name)
    if run_dir.exists() or run_dir.is_symlink():
        raise FileExistsError(f"Choose a new refit run directory: {run_dir}")
    validation, dataset_dir, evidence = _validation_inputs(validation_run)
    protocol = _protocol(validation)
    run_dir.mkdir(parents=True, exist_ok=False)
    status_path = run_dir / "refit_status.json"
    status = {"run_id": run_id, "status": "running", "completed_fits": 0}
    write_json(status_path, status)
    try:
        files = {}
        for key, name in _RAW_INPUTS.items():
            source = _local_file(dataset_dir, name)
            target = run_dir / name
            _copy_input(source, target, _RAW_INPUT_SHA256[key])
            files[key] = target
        for key, source in evidence.items():
            target = run_dir / _FROZEN_FILES[key]
            _copy_input(source, target, _VALIDATION_SHA256[key])
            files[key] = target

        files["protocol"] = write_json(run_dir / _FROZEN_FILES["protocol"], protocol)
        runtime = configure_training_runtime({"cpu_threads": _CPU_THREADS})
        package_versions = {item.metadata["Name"]: item.version for item in distributions()}
        validation_packages = validation.get("package_versions", {})
        tracked_packages = ("numpy", "pandas", "torch", "stable_baselines3", "gymnasium")
        version_differences = {
            name: {"validation": validation_packages.get(name), "refit": package_versions.get(name)}
            for name in tracked_packages
            if validation_packages.get(name) != package_versions.get(name)
        }
        provenance = {
            **_git_provenance(),
            "runtime": runtime,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "package_versions": package_versions,
            "validation_python_version": validation.get("python_version"),
            "validation_package_differences": version_differences,
            "validation_run_id": validation["run_id"],
            "validation_revision": validation["git_revision"],
        }
        usable = _prepare_refit_frame(files, protocol)
        scaler = FeatureStandardizer(protocol["environment"]["feature_columns"]).fit(usable)
        files["pretest_scaler"] = scaler.save(run_dir / "pretest_scaler.json")
        training = scaler.transform(usable)

        checkpoints = []
        for condition, penalties in protocol["conditions"].items():
            environment = {**protocol["environment"], **penalties}
            for seed in protocol["seeds"]:
                print(f"Refitting {condition}, seed {seed}", flush=True)
                agent = create_agent("ppo", protocol["ppo"])
                train_agent(
                    agent,
                    PortfolioEnv(training, environment),
                    seed,
                    total_timesteps=protocol["requested_steps"],
                )
                runtime["training_device"] = str(agent.model.device)
                actual_steps = int(agent.model.num_timesteps)
                if actual_steps != _refit_steps(protocol):
                    raise RuntimeError(
                        f"Unexpected refit rollout budget for {condition}, seed {seed}"
                    )
                path = agent.save(run_dir / "checkpoints" / condition / f"seed_{seed}.zip")
                checkpoints.append(
                    {
                        "condition": condition,
                        "seed": seed,
                        "path": path.relative_to(run_dir).as_posix(),
                        "sha256": sha256_file(path),
                        "actual_steps": actual_steps,
                    }
                )
                status["completed_fits"] = len(checkpoints)
                write_json(status_path, status)

        manifest = {
            "schema_version": 1,
            "stage": "frozen",
            "run_id": run_id,
            "provenance": provenance,
            "protocol": protocol,
            "files": {
                key: {"path": path.relative_to(run_dir).as_posix(), "sha256": sha256_file(path)}
                for key, path in files.items()
            },
            "checkpoints": checkpoints,
        }
        _verify_manifest(run_dir, manifest)
        pending = write_json(run_dir / "freeze_manifest.pending", manifest)
        write_json(status_path, {**status, "status": "complete"})
        return pending.replace(run_dir / _MANIFEST_NAME)
    except KeyboardInterrupt:
        write_json(status_path, {**status, "status": "interrupted"})
        raise
    except Exception as exc:
        write_json(status_path, {**status, "status": "failed", "error_type": type(exc).__name__})
        raise


def _verify_manifest(run_dir: Path, manifest: dict) -> dict[str, Path]:
    if (
        manifest["schema_version"] != 1
        or manifest["stage"] != "frozen"
        or manifest["run_id"] != run_dir.name
        or validate_run_id(manifest["run_id"]) != manifest["run_id"]
    ):
        raise ValueError("Unsupported or incomplete frozen study manifest")
    protocol = manifest["protocol"]
    if (
        set(protocol) != _PROTOCOL_KEYS
        or protocol["seeds"] != _SEEDS
        or protocol["conditions"] != REWARD_CONDITIONS
        or protocol["requested_steps"] != _REQUESTED_STEPS
        or protocol["baselines"] != _BASELINES
        or protocol["bootstrap"] != _BOOTSTRAP
        or protocol["costs"] != _costs(protocol["environment"])
        or protocol["primary_condition"] != "turnover_only"
        or protocol["primary_scenario"] != "base"
        or protocol["feed"] != "sip"
        or protocol["adjustment"] != "all"
        or protocol["pretest_start"] != _PRETEST_START
        or protocol["pretest_end"] != _PRETEST_END
        or protocol["test_start"] != _TEST_START
        or protocol["test_end"] != _TEST_END
    ):
        raise ValueError("Frozen study protocol differs from the expected study")
    records = manifest["files"]
    if set(records) != set(_FROZEN_FILES):
        raise ValueError("Frozen study does not have the required file records")
    for key, expected in {**_RAW_INPUT_SHA256, **_VALIDATION_SHA256}.items():
        if records[key]["sha256"] != expected:
            raise ValueError(f"Frozen source does not match the accepted snapshot: {key}")
    files = {}
    for key, path in _FROZEN_FILES.items():
        if records[key]["path"] != path:
            raise ValueError(f"Unexpected frozen file path for {key}")
        files[key] = _verified_file(run_dir, path, records[key]["sha256"])

    if json.loads(files["protocol"].read_text(encoding="utf-8")) != protocol:
        raise ValueError("Frozen protocol differs from the protocol recorded before refit")
    validation = json.loads(files["validation_manifest"].read_text(encoding="utf-8"))
    provenance = manifest["provenance"]
    if (
        protocol != _protocol(validation)
        or provenance["validation_run_id"] != validation["run_id"]
        or provenance["validation_revision"] != validation["git_revision"]
    ):
        raise ValueError("Frozen settings differ from the accepted validation settings")
    scaler = FeatureStandardizer.load(files["pretest_scaler"])
    if scaler.columns != protocol["environment"]["feature_columns"]:
        raise ValueError("Frozen scaler feature order differs from the PPO input order")

    expected_pairs = set(product(protocol["conditions"], protocol["seeds"]))
    pairs = [(row["condition"], row["seed"]) for row in manifest["checkpoints"]]
    if len(pairs) != len(expected_pairs) or set(pairs) != expected_pairs:
        raise ValueError("Frozen study is missing or repeats condition/seed checkpoints")
    for row in manifest["checkpoints"]:
        expected_path = f"checkpoints/{row['condition']}/seed_{row['seed']}.zip"
        if row["path"] != expected_path or row["actual_steps"] != _refit_steps(protocol):
            raise ValueError("Frozen checkpoint paths and refit step counts must match the study")
        _verified_file(run_dir, expected_path, row["sha256"])
    return files


def load_frozen_study(run_dir: Path) -> tuple[dict, dict[str, Path]]:
    """Validate a complete frozen study before permitting any holdout access."""
    if run_dir.is_symlink():
        raise ValueError("A frozen run directory cannot be a symlink")
    run_dir = run_dir.resolve()
    manifest_path = _local_file(run_dir, _MANIFEST_NAME)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    try:
        files = _verify_manifest(run_dir, manifest)
    except (KeyError, TypeError, AttributeError, ZeroDivisionError) as exc:
        raise ValueError("Invalid frozen study manifest or referenced metadata") from exc
    return manifest, files
