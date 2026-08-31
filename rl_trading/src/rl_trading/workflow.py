from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from rl_trading.config.loader import load_yaml
from rl_trading.data.dataset import build_research_dataset
from rl_trading.data.downloader import download_all_data
from rl_trading.experiment.runner import run_full_experiment
from rl_trading.utils.paths import CONFIG_DIR, PROJECT_ROOT, RESULTS_DIR
from rl_trading.utils.runtime import load_environment_file
from rl_trading.validation.sanity import (
    sanity_check_processed_dataset,
    sanity_check_raw_data,
    sanity_check_run,
)


REPOSITORY_ROOT = PROJECT_ROOT.parent


def _load_project_environment() -> dict[str, str]:
    """Load rl_trading/.env while preserving explicitly exported values."""
    return load_environment_file(
        PROJECT_ROOT / ".env",
        override=False,
    )


def _write_report(name: str, payload: dict[str, Any]) -> Path:
    directory = RESULTS_DIR / "sanity"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(
        json.dumps(payload, indent=2, default=str),
        encoding="utf_8",
    )
    return path


def _require_data_credentials() -> None:
    _load_project_environment()
    missing = [
        name
        for name in [
            "ALPACA_API_KEY_ID",
            "ALPACA_API_SECRET_KEY",
            "FRED_API_KEY",
        ]
        if not os.environ.get(name)
    ]
    if missing:
        raise RuntimeError(
            "Missing required environment variables: " + ", ".join(missing)
        )


def run_test_gate() -> None:
    result = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "run_all_tests.py")],
        cwd=PROJECT_ROOT,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Fast correctness gate failed with exit code {result.returncode}"
        )


def download_raw_data(*, feed: str | None = None) -> dict[str, Any]:
    """Download only the configured raw sources and validate them."""
    _require_data_credentials()
    data_config = load_yaml(CONFIG_DIR / "data.yaml")
    selected_feed = str(
        feed
        or os.environ.get("ALPACA_DATA_FEED")
        or data_config.get("market_feed", "iex")
    ).lower()
    if selected_feed not in {"iex", "sip"}:
        raise ValueError("Alpaca feed must be 'iex' or 'sip'")
    os.environ["ALPACA_DATA_FEED"] = selected_feed

    raw_dir = PROJECT_ROOT / data_config["raw_dir"]
    download_all_data(
        data_config["symbols"],
        data_config["start_date"],
        data_config["end_date"],
        raw_dir,
        market_feed=selected_feed,
        market_adjustment=data_config.get("market_adjustment", "all"),
        macro_series=data_config.get("macro_series", []),
        macro_release_lag_business_days=data_config.get(
            "macro_release_lag_business_days",
            1,
        ),
    )
    return sanity_check_raw_data(
        raw_dir,
        expected_symbols=data_config["symbols"],
        expected_macro_series=data_config.get("macro_series", []),
    )


def build_dataset_from_raw() -> dict[str, Any]:
    """Build and validate the causal research dataset from saved raw files."""
    data_config = load_yaml(CONFIG_DIR / "data.yaml")
    experiment_config = load_yaml(CONFIG_DIR / "experiment.yaml")
    environment_config = load_yaml(CONFIG_DIR / "environment.yaml")
    raw_dir = PROJECT_ROOT / data_config["raw_dir"]
    research_dir = PROJECT_ROOT / data_config["processed_dir"] / "research"

    market_path = raw_dir / "market" / "market.csv"
    macro_path = raw_dir / "macro" / "macro.csv"
    if not market_path.exists() or not macro_path.exists():
        raise FileNotFoundError(
            "Raw market and macro files are required before dataset construction"
        )
    market = pd.read_csv(market_path)
    macro = pd.read_csv(macro_path)
    build_research_dataset(
        market,
        macro,
        feature_columns=environment_config["feature_columns"],
        train_start=experiment_config["train_start"],
        train_end=experiment_config["train_end"],
        validation_start=experiment_config["validation_start"],
        validation_end=experiment_config["validation_end"],
        test_start=experiment_config["test_start"],
        test_end=experiment_config["test_end"],
        output_dir=research_dir,
        benchmark_symbol=environment_config["benchmark_symbol"],
    )
    return sanity_check_processed_dataset(
        research_dir,
        expected_symbols=data_config["symbols"],
        feature_columns=environment_config["feature_columns"],
    )


def prepare_data(*, feed: str | None = None) -> dict[str, Any]:
    """Download, validate, build, and validate the full research dataset."""
    raw_report = download_raw_data(feed=feed)
    dataset_report = build_dataset_from_raw()
    return {"raw": raw_report, "dataset": dataset_report}


def validate_reusable_data() -> dict[str, Any]:
    data_config = load_yaml(CONFIG_DIR / "data.yaml")
    environment_config = load_yaml(CONFIG_DIR / "environment.yaml")
    raw_dir = PROJECT_ROOT / data_config["raw_dir"]
    research_dir = PROJECT_ROOT / data_config["processed_dir"] / "research"

    raw_report = sanity_check_raw_data(
        raw_dir,
        expected_symbols=data_config["symbols"],
        expected_macro_series=data_config.get("macro_series", []),
    )
    dataset_report = sanity_check_processed_dataset(
        research_dir,
        expected_symbols=data_config["symbols"],
        feature_columns=environment_config["feature_columns"],
    )
    return {"raw": raw_report, "dataset": dataset_report}


def _start_visualizer() -> dict[str, Any]:
    launcher = PROJECT_ROOT / "visualizer" / "start_visualizer.py"
    if not launcher.exists():
        return {
            "started": False,
            "reason": f"Visualizer launcher is missing: {launcher}",
        }
    result = subprocess.run(
        [
            sys.executable,
            str(launcher),
            "--background",
            "--results-dir",
            str(RESULTS_DIR / "experiments"),
        ],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    return {
        "started": result.returncode == 0,
        "returncode": result.returncode,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
        "url": "http://localhost:5173",
    }


def run_workflow(
    *,
    run_id: str,
    profile: str,
    reuse_data: bool,
    feed: str | None,
    run_tests: bool,
    visualizer: bool,
) -> dict[str, Any]:
    _load_project_environment()
    started = datetime.now(timezone.utc).isoformat()
    if run_tests:
        run_test_gate()

    preflight = (
        validate_reusable_data()
        if reuse_data
        else prepare_data(feed=feed)
    )
    preflight_path = _write_report(
        f"{run_id}_preflight.json",
        {
            "run_id": run_id,
            "started_at_utc": started,
            **preflight,
        },
    )

    visualizer_status = (
        _start_visualizer()
        if visualizer
        else {"started": False, "reason": "disabled"}
    )
    if visualizer_status.get("started"):
        os.environ.setdefault(
            "VISUALIZER_INGEST_URL",
            "http://127.0.0.1:8080/api/ingest",
        )
    elif visualizer:
        print(
            "Visualizer did not start automatically; training will continue and "
            "the replay log will still be recorded."
        )
        if visualizer_status.get("stderr"):
            print(visualizer_status["stderr"])

    verdict = run_full_experiment(
        run_id,
        profile_name=profile,
    )
    run_dir = RESULTS_DIR / "experiments" / run_id
    final_sanity = sanity_check_run(run_dir)
    final_path = _write_report(
        f"{run_id}_final.json",
        final_sanity,
    )

    output = {
        "run_id": run_id,
        "profile": profile,
        "preflight_report": str(preflight_path),
        "final_sanity_report": str(final_path),
        "visualizer": visualizer_status,
        "dashboard": str(run_dir / "dashboard" / "index.html"),
        "replay": str(run_dir / "replay" / "events.jsonl"),
        "verdict": verdict,
    }
    print(json.dumps(output, indent=2, default=str))
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run CSCEDRL from correctness checks through data sanity, laptop-sized "
            "RL training, frozen testing, and replay recording."
        )
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--profile",
        default="laptop",
        choices=["laptop", "research"],
    )
    parser.add_argument("--feed", choices=["iex", "sip"], default=None)
    parser.add_argument("--reuse-data", action="store_true")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--no-visualizer", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_workflow(
        run_id=args.run_id,
        profile=args.profile,
        reuse_data=args.reuse_data,
        feed=args.feed,
        run_tests=not args.skip_tests,
        visualizer=not args.no_visualizer,
    )
    return 0
