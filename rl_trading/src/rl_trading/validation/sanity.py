from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _date(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise RuntimeError(f"Invalid timestamp: {value!r}")
    return timestamp


def sanity_check_raw_data(
    raw_dir: Path,
    *,
    expected_symbols: list[str],
    expected_macro_series: list[str],
) -> dict[str, Any]:
    """Validate downloaded market and point-in-time macro data before training."""
    raw_dir = Path(raw_dir)
    market_path = raw_dir / "market" / "market.csv"
    metadata_path = raw_dir / "market" / "market_metadata.json"
    macro_path = raw_dir / "macro" / "macro_initial_releases.csv"

    for path in [market_path, metadata_path, macro_path]:
        _assert(path.exists(), f"Required raw data file is missing: {path}")

    market = pd.read_csv(market_path, parse_dates=["timestamp"])
    required_market = {"timestamp", "symbol", "open", "high", "low", "close", "volume"}
    _assert(
        required_market.issubset(market.columns),
        f"Market data is missing columns: {sorted(required_market.difference(market.columns))}",
    )
    _assert(not market.empty, "Market data is empty")
    _assert(not market["timestamp"].isna().any(), "Market data contains invalid timestamps")
    _assert(
        market.duplicated(["timestamp", "symbol"]).sum() == 0,
        "Market data contains duplicate timestamp/symbol rows",
    )

    symbols = sorted(market["symbol"].astype(str).unique())
    _assert(
        symbols == sorted(expected_symbols),
        f"Downloaded symbols {symbols} do not match configured symbols {sorted(expected_symbols)}",
    )
    numeric_market = market[["open", "high", "low", "close", "volume"]].apply(
        pd.to_numeric,
        errors="coerce",
    )
    _assert(
        np.isfinite(numeric_market.to_numpy(dtype=float)).all(),
        "Market data contains missing or nonfinite numeric values",
    )
    _assert(
        (numeric_market[["open", "high", "low", "close"]] > 0.0).all().all(),
        "Market prices must be positive",
    )

    metadata = json.loads(metadata_path.read_text(encoding="utf_8"))
    _assert(metadata.get("adjustment") == "all", "Market adjustment must be 'all'")
    _assert(metadata.get("actual_feed") in {"iex", "sip"}, "Unexpected Alpaca market feed")
    _assert(int(metadata.get("rows", 0)) == len(market), "Market metadata row count is stale")

    macro = pd.read_csv(
        macro_path,
        parse_dates=["timestamp", "initial_release_at", "available_at"],
    )
    required_macro = {
        "series_id",
        "timestamp",
        "initial_release_at",
        "available_at",
        "value",
    }
    _assert(
        required_macro.issubset(macro.columns),
        f"Macro data is missing columns: {sorted(required_macro.difference(macro.columns))}",
    )
    _assert(not macro.empty, "Macro initial-release data is empty")
    macro_series = sorted(macro["series_id"].astype(str).unique())
    _assert(
        set(expected_macro_series).issubset(macro_series),
        f"Macro data is missing configured series: {sorted(set(expected_macro_series).difference(macro_series))}",
    )
    _assert(
        bool((macro["available_at"] >= macro["initial_release_at"]).all()),
        "Macro data exposes at least one value before its recorded initial release",
    )
    macro_values = pd.to_numeric(macro["value"], errors="coerce")
    _assert(
        np.isfinite(macro_values.to_numpy(dtype=float)).all(),
        "Macro values contain missing or nonfinite observations",
    )

    return {
        "status": "pass",
        "market_rows": int(len(market)),
        "market_symbols": symbols,
        "market_first_timestamp": str(market["timestamp"].min().date()),
        "market_last_timestamp": str(market["timestamp"].max().date()),
        "market_feed": metadata["actual_feed"],
        "market_adjustment": metadata["adjustment"],
        "macro_rows": int(len(macro)),
        "macro_series": macro_series,
        "macro_first_available_at": str(macro["available_at"].min().date()),
        "macro_last_available_at": str(macro["available_at"].max().date()),
    }


def sanity_check_processed_dataset(
    research_dir: Path,
    *,
    expected_symbols: list[str],
    feature_columns: list[str],
) -> dict[str, Any]:
    """Validate complete, finite chronological splits and scaler isolation."""
    research_dir = Path(research_dir)
    manifest_path = research_dir / "dataset_manifest.json"
    _assert(manifest_path.exists(), f"Missing dataset manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf_8"))
    _assert(
        manifest.get("test_used_to_fit_scaler") is False,
        "Dataset manifest indicates that test data contributed to scaler fitting",
    )
    _assert(
        manifest.get("symbols") == sorted(expected_symbols),
        "Dataset manifest symbols do not match configuration",
    )
    _assert(
        manifest.get("feature_columns") == list(feature_columns),
        "Dataset manifest features do not match environment configuration",
    )

    names = [
        "development_train",
        "development_validation",
        "final_pretest",
        "final_test",
    ]
    frames: dict[str, pd.DataFrame] = {}
    expected_symbol_set = set(expected_symbols)
    summaries: dict[str, Any] = {}

    for name in names:
        path = research_dir / f"{name}.csv"
        _assert(path.exists(), f"Missing research split: {path}")
        frame = pd.read_csv(path, parse_dates=["timestamp"])
        _assert(not frame.empty, f"Research split is empty: {name}")
        _assert(not frame["timestamp"].isna().any(), f"Invalid timestamps in {name}")
        _assert(
            not frame.duplicated(["timestamp", "symbol"]).any(),
            f"Duplicate timestamp/symbol rows in {name}",
        )
        _assert(
            set(feature_columns).issubset(frame.columns),
            f"Missing configured features in {name}",
        )
        values = frame[feature_columns].apply(pd.to_numeric, errors="coerce")
        _assert(
            np.isfinite(values.to_numpy(dtype=float)).all(),
            f"Nonfinite features in {name}",
        )
        for timestamp, group in frame.groupby("timestamp", sort=False):
            _assert(
                set(group["symbol"].astype(str)) == expected_symbol_set
                and len(group) == len(expected_symbols),
                f"Incomplete symbol cross-section in {name} at {timestamp}",
            )
        frames[name] = frame
        summaries[name] = {
            "rows": int(len(frame)),
            "timestamps": int(frame["timestamp"].nunique()),
            "start": str(frame["timestamp"].min().date()),
            "end": str(frame["timestamp"].max().date()),
        }

    train_end = frames["development_train"]["timestamp"].max()
    validation_start = frames["development_validation"]["timestamp"].min()
    validation_end = frames["development_validation"]["timestamp"].max()
    test_start = frames["final_test"]["timestamp"].min()
    _assert(train_end < validation_start, "Training and validation splits overlap")
    _assert(validation_end < test_start, "Validation and final test splits overlap")
    _assert(
        frames["final_pretest"]["timestamp"].max() < test_start,
        "Final pretest data overlaps the frozen final test",
    )

    for scaler_name in ["development_scaler.json", "final_scaler.json"]:
        _assert(
            (research_dir / scaler_name).exists(),
            f"Missing scaler artifact: {scaler_name}",
        )

    return {
        "status": "pass",
        "splits": summaries,
        "test_used_to_fit_scaler": False,
        "features": len(feature_columns),
        "symbols": len(expected_symbols),
    }


def sanity_check_run(run_dir: Path) -> dict[str, Any]:
    """Validate final protocol, result, and replay artifacts after training."""
    run_dir = Path(run_dir)
    manifest_path = run_dir / "run_manifest.json"
    selection_path = run_dir / "selection_plan.json"
    replay_path = run_dir / "replay" / "replay_manifest.json"
    final_dir = run_dir / "final"

    manifest = json.loads(manifest_path.read_text(encoding="utf_8"))
    if manifest.get("status") == "development_complete":
        for path in [selection_path, replay_path, run_dir / "development" / "development_summary.csv"]:
            _assert(path.exists(), f"Missing development artifact: {path}")
        selection = json.loads(selection_path.read_text(encoding="utf_8"))
        replay = json.loads(replay_path.read_text(encoding="utf_8"))
        _assert(selection.get("test_data_used_for_selection") is False, "Test was used to select")
        _assert(manifest.get("test_data_loaded") is False, "Frozen test was opened")
        _assert(selection.get("frozen") is True, "Selection was not frozen")
        _assert(manifest.get("selection_frozen") is True, "Selection was not frozen")
        _assert(replay.get("replay_complete") is True, "Replay was not finalized")
        _assert(int(replay.get("event_count", 0)) > 0, "No development events")
        return {
            "status": "pass", "run_id": manifest.get("run_id"),
            "profile": manifest.get("profile"), "claim": "DEVELOPMENT ONLY — NOT TESTED",
            "replay_event_count": int(replay["event_count"]),
            "replay_sha256": replay.get("sha256"),
        }

    for path in [
        manifest_path,
        selection_path,
        replay_path,
        final_dir / "outperformance_verdict.json",
        final_dir / "final_summary.json",
        final_dir / "rl_seed_metrics.csv",
        final_dir / "rl_aggregate_metrics.csv",
        final_dir / "all_strategy_metrics.csv",
    ]:
        _assert(path.exists(), f"Missing final experiment artifact: {path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf_8"))
    selection = json.loads(selection_path.read_text(encoding="utf_8"))
    replay = json.loads(replay_path.read_text(encoding="utf_8"))
    summary = json.loads(
        (final_dir / "final_summary.json").read_text(encoding="utf_8")
    )

    _assert(manifest.get("status") == "complete", "Experiment manifest is not complete")
    _assert(manifest.get("selection_frozen") is True, "Selection was not frozen")
    _assert(manifest.get("test_data_loaded") is True, "Final test was not recorded as loaded")
    _assert(selection.get("frozen") is True, "Selection plan is not frozen")
    _assert(
        selection.get("test_data_used_for_selection") is False,
        "Final test data was used during model selection",
    )
    _assert(replay.get("replay_complete") is True, "Replay recording is incomplete")
    _assert(int(replay.get("event_count", 0)) > 0, "Replay event log is empty")

    seed_metrics = pd.read_csv(final_dir / "rl_seed_metrics.csv")
    _assert(not seed_metrics.empty, "RL seed metrics are empty")
    numeric = seed_metrics.select_dtypes(include=["number"])
    finite_columns = [
        column
        for column in numeric.columns
        if column not in {"seed"}
    ]
    for column in finite_columns:
        values = numeric[column].dropna().to_numpy(dtype=float)
        _assert(
            all(math.isfinite(float(value)) for value in values),
            f"Nonfinite final metric values in {column}",
        )

    return {
        "status": "pass",
        "run_id": manifest.get("run_id"),
        "profile": manifest.get("profile"),
        "claim": summary.get("claim"),
        "supported_algorithms": summary.get("supported_algorithms", []),
        "replay_event_count": int(replay["event_count"]),
        "replay_sha256": replay.get("sha256"),
    }
