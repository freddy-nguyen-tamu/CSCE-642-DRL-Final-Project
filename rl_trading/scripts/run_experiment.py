from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from rl_trading.config.loader import load_yaml
from rl_trading.data.dataset import build_research_dataset
from rl_trading.data.downloader import download_all_data
from rl_trading.experiment.runner import run_full_experiment
from rl_trading.utils.paths import CONFIG_DIR, PROJECT_ROOT


def prepare_data() -> None:
    data_config = load_yaml(CONFIG_DIR / "data.yaml")
    experiment_config = load_yaml(
        CONFIG_DIR / "experiment.yaml"
    )
    environment_config = load_yaml(
        CONFIG_DIR / "environment.yaml"
    )

    raw_dir = PROJECT_ROOT / data_config["raw_dir"]
    feed = os.environ.get(
        "ALPACA_DATA_FEED",
        data_config.get("market_feed", "iex"),
    )

    download_all_data(
        data_config["symbols"],
        data_config["start_date"],
        data_config["end_date"],
        raw_dir,
        market_feed=feed,
        market_adjustment=data_config.get(
            "market_adjustment",
            "all",
        ),
        macro_series=data_config.get(
            "macro_series",
            [],
        ),
        macro_release_lag_business_days=data_config.get(
            "macro_release_lag_business_days",
            1,
        ),
    )

    market = pd.read_csv(
        raw_dir / "market" / "market.csv"
    )
    macro = pd.read_csv(
        raw_dir / "macro" / "macro.csv"
    )

    build_research_dataset(
        market,
        macro,
        feature_columns=environment_config[
            "feature_columns"
        ],
        train_start=experiment_config["train_start"],
        train_end=experiment_config["train_end"],
        validation_start=experiment_config[
            "validation_start"
        ],
        validation_end=experiment_config[
            "validation_end"
        ],
        test_start=experiment_config["test_start"],
        test_end=experiment_config["test_end"],
        output_dir=(
            PROJECT_ROOT
            / data_config["processed_dir"]
            / "research"
        ),
        benchmark_symbol=environment_config[
            "benchmark_symbol"
        ],
    )


def validate_reusable_data() -> None:
    """Refuse --reuse-data when the saved manifest no longer matches config."""
    data_config = load_yaml(CONFIG_DIR / "data.yaml")
    experiment_config = load_yaml(
        CONFIG_DIR / "experiment.yaml"
    )
    environment_config = load_yaml(
        CONFIG_DIR / "environment.yaml"
    )
    research_dir = (
        PROJECT_ROOT
        / data_config["processed_dir"]
        / "research"
    )
    manifest_path = research_dir / "dataset_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            "--reuse-data requires dataset_manifest.json"
        )

    manifest = json.loads(
        manifest_path.read_text(encoding="utf_8")
    )
    if manifest.get("feature_columns") != environment_config[
        "feature_columns"
    ]:
        raise RuntimeError(
            "Saved dataset feature columns do not match current environment config"
        )
    if manifest.get("symbols") != sorted(data_config["symbols"]):
        raise RuntimeError(
            "Saved dataset symbols do not match current data config"
        )

    expected_ranges = {
        "development_train_end": experiment_config["train_end"],
        "validation_end": experiment_config["validation_end"],
        "test_end": experiment_config["test_end"],
    }
    for key, expected in expected_ranges.items():
        actual = manifest.get(key)
        if actual != expected:
            raise RuntimeError(
                f"Saved dataset {key}={actual!r} does not match config {expected!r}"
            )

    for name in [
        "development_train.csv",
        "development_validation.csv",
        "final_pretest.csv",
        "final_test.csv",
        "development_scaler.json",
        "final_scaler.json",
    ]:
        if not (research_dir / name).exists():
            raise FileNotFoundError(
                research_dir / name
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-id",
        required=True,
    )
    parser.add_argument(
        "--reuse-data",
        action="store_true",
    )
    args = parser.parse_args()

    if args.reuse_data:
        validate_reusable_data()
    else:
        prepare_data()

    verdict = run_full_experiment(args.run_id)
    print(
        json.dumps(
            verdict,
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
