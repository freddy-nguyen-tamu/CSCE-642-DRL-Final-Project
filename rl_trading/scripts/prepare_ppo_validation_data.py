from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

import pandas as pd
from requests import RequestException

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from rl_trading.config.loader import load_yaml
from rl_trading.data.dataset import (
    build_development_dataset,
    validate_split_boundaries,
)
from rl_trading.data.sources.fred_source import fetch_macro_data
from rl_trading.data.sources.market_source import fetch_market_data
from rl_trading.utils.paths import CONFIG_DIR
from rl_trading.utils.runtime import load_environment_file


def prepare_validation_data(output_dir: Path) -> Path:
    """Download the configured history through validation and write development data."""
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")

    data = load_yaml(CONFIG_DIR / "data.yaml")
    experiment = load_yaml(CONFIG_DIR / "experiment.yaml")
    environment = load_yaml(CONFIG_DIR / "environment.yaml")
    split_keys = (
        "train_start",
        "train_end",
        "validation_start",
        "validation_end",
        "test_start",
        "test_end",
    )
    split_dates = {
        key: date.fromisoformat(str(experiment[key])).isoformat()
        for key in split_keys
    }
    boundaries = validate_split_boundaries(**split_dates)
    start = date.fromisoformat(str(data["start_date"]))
    cutoff = date.fromisoformat(split_dates["validation_end"])
    if (
        start > boundaries["train_start"].date()
        or date.fromisoformat(str(data["end_date"])) < cutoff
    ):
        raise ValueError("Configured source dates must cover training through validation")

    symbols = data["symbols"]
    features = environment["feature_columns"]
    benchmark = environment["benchmark_symbol"]
    if len(symbols) != 10 or len(set(symbols)) != 10 or benchmark not in symbols:
        raise ValueError("The PPO study requires 10 unique symbols including its benchmark")
    if len(features) != 29 or len(set(features)) != 29:
        raise ValueError("The PPO study requires 29 unique feature columns")

    load_environment_file(PROJECT_ROOT / ".env", override=False)
    feed = (
        os.environ.get("ALPACA_DATA_FEED") or data.get("market_feed", "iex")
    ).lower()
    if feed not in {"iex", "sip"}:
        raise ValueError("Alpaca feed must be 'iex' or 'sip'")
    missing = [
        key
        for key in ("ALPACA_API_KEY_ID", "ALPACA_API_SECRET_KEY", "FRED_API_KEY")
        if not os.environ.get(key)
    ]
    if missing:
        raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")

    output_dir.mkdir(parents=True, exist_ok=False)
    raw_dir = output_dir / "raw"
    market_adjustment = data.get("market_adjustment", "all")
    macro_series = data["macro_series"]
    macro_lag = data.get("macro_release_lag_business_days", 1)
    # Alpaca's end is inclusive. Use the end of the UTC day to include its daily bar.
    market_end = f"{cutoff.isoformat()}T23:59:59Z"
    market = fetch_market_data(
        symbols,
        start.isoformat(),
        market_end,
        raw_dir / "market",
        feed=feed,
        adjustment=market_adjustment,
    )
    if not pd.to_datetime(market["timestamp"]).between(
        pd.Timestamp(start), pd.Timestamp(cutoff)
    ).all():
        raise ValueError("Alpaca returned market data outside the requested dates")

    macro = fetch_macro_data(
        macro_series,
        start.isoformat(),
        cutoff.isoformat(),
        raw_dir / "macro",
        release_lag_business_days=macro_lag,
    )
    releases = pd.read_csv(
        raw_dir / "macro" / "macro_initial_releases.csv",
        parse_dates=["timestamp", "initial_release_at"],
    )
    # Check observation and vintage dates. Availability can follow the release by design.
    for column in ("timestamp", "initial_release_at"):
        if not releases[column].between(pd.Timestamp(start), pd.Timestamp(cutoff)).all():
            raise ValueError(f"FRED returned {column} outside the requested dates")

    frames = build_development_dataset(
        market,
        macro,
        feature_columns=features,
        expected_symbols=symbols,
        benchmark_symbol=benchmark,
        boundaries=boundaries,
        output_dir=output_dir,
    )
    train = frames["development_train"]["timestamp"]
    validation = frames["development_validation"]["timestamp"]
    manifest = {
        "feature_columns": features,
        "symbols": sorted(symbols),
        "benchmark_symbol": benchmark,
        "first_usable_timestamp": train.min().date().isoformat(),
        "development_train_start": train.min().date().isoformat(),
        "development_train_end": train.max().date().isoformat(),
        "development_train_timestamps": int(train.nunique()),
        "validation_start": validation.min().date().isoformat(),
        "validation_end": validation.max().date().isoformat(),
        "validation_timestamps": int(validation.nunique()),
        "validation_cutoff": cutoff.isoformat(),
        "test_used_to_fit_scaler": False,
        "source": {
            "start_date": start.isoformat(),
            "alpaca_end": market_end,
            "market_feed": feed,
            "market_adjustment": market_adjustment,
            "fred_end": cutoff.isoformat(),
            "macro_series": macro_series,
            "macro_release_lag_business_days": macro_lag,
        },
    }
    manifest_path = output_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download and build the training and validation splits for the PPO study."
    )
    parser.add_argument(
        "--output-dir", required=True, type=Path, help="New directory for the dataset."
    )
    args = parser.parse_args(argv)
    try:
        manifest = prepare_validation_data(args.output_dir)
    except RequestException as exc:
        # Some connection exceptions include the FRED query string and its key.
        parser.exit(
            1,
            f"Data download failed ({type(exc).__name__}). "
            "Use a new output directory when retrying.\n",
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Dataset preparation failed: {exc}\n")
    print(f"Development dataset ready. Manifest at {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
