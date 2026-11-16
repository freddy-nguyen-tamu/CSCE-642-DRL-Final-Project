from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from rl_trading.data.aligner import align_sources
from rl_trading.data.cleaner import clean_market_data
from rl_trading.features.pipeline import build_features
from rl_trading.features.scaling import FeatureStandardizer


def validate_split_boundaries(
    *,
    train_start: str,
    train_end: str,
    validation_start: str,
    validation_end: str,
    test_start: str,
    test_end: str,
) -> dict[str, pd.Timestamp]:
    boundaries = {
        "train_start": pd.Timestamp(train_start),
        "train_end": pd.Timestamp(train_end),
        "validation_start": pd.Timestamp(validation_start),
        "validation_end": pd.Timestamp(validation_end),
        "test_start": pd.Timestamp(test_start),
        "test_end": pd.Timestamp(test_end),
    }

    if not (
        boundaries["train_start"] <= boundaries["train_end"]
        < boundaries["validation_start"] <= boundaries["validation_end"]
        < boundaries["test_start"] <= boundaries["test_end"]
    ):
        raise ValueError(
            "Research split boundaries must be chronological and nonoverlapping"
        )

    return boundaries


def _keep_complete_feature_cross_sections(
    data: pd.DataFrame,
    *,
    feature_columns: list[str],
    expected_symbols: list[str],
) -> pd.DataFrame:
    working = data.copy()
    working["timestamp"] = pd.to_datetime(
        working["timestamp"],
        errors="coerce",
    )

    if working["timestamp"].isna().any():
        raise ValueError("Engineered data contains invalid timestamps")

    missing_features = sorted(
        set(feature_columns).difference(working.columns)
    )
    if missing_features:
        raise ValueError(
            f"Missing configured feature columns: {missing_features}"
        )

    numeric = working[feature_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )
    finite_mask = np.isfinite(
        numeric.to_numpy(dtype=float)
    ).all(axis=1)
    working = working.loc[finite_mask].copy()

    expected = set(expected_symbols)
    valid_timestamps = []
    for timestamp, group in working.groupby("timestamp", sort=True):
        symbols = set(group["symbol"].astype(str))
        if symbols == expected and len(group) == len(expected_symbols):
            valid_timestamps.append(timestamp)

    usable = working[
        working["timestamp"].isin(valid_timestamps)
    ].copy()

    usable = usable.sort_values(
        ["timestamp", "symbol"],
        kind="stable",
    ).reset_index(drop=True)

    if usable.empty:
        raise ValueError(
            "No complete timestamps remain after causal feature warm-up"
        )

    return usable


def _prepare_features(
    market: pd.DataFrame,
    macro: pd.DataFrame | None,
    *,
    feature_columns: list[str],
    benchmark_symbol: str,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    cleaned_market = clean_market_data(market)
    expected_symbols = sorted(
        cleaned_market["symbol"].astype(str).unique()
    )

    if benchmark_symbol not in expected_symbols:
        raise ValueError(
            f"Benchmark symbol {benchmark_symbol} is not in the market universe"
        )

    aligned = align_sources(
        cleaned_market,
        macro=macro,
    )
    engineered = build_features(
        aligned,
        benchmark_symbol=benchmark_symbol,
    )
    engineered = engineered.sort_values(
        ["timestamp", "symbol"],
        kind="stable",
    ).reset_index(drop=True)

    usable = _keep_complete_feature_cross_sections(
        engineered,
        feature_columns=feature_columns,
        expected_symbols=expected_symbols,
    )

    return engineered, usable, expected_symbols


def build_development_dataset(
    market: pd.DataFrame,
    macro: pd.DataFrame,
    *,
    feature_columns: list[str],
    expected_symbols: list[str],
    benchmark_symbol: str,
    boundaries: dict[str, pd.Timestamp],
    output_dir: Path,
) -> dict[str, pd.DataFrame]:
    """Write development splits using a scaler fitted on training rows."""
    cutoff = boundaries["validation_end"]
    if (pd.to_datetime(market["timestamp"]) > cutoff).any():
        raise ValueError("Downloaded market timestamps exceed the validation cutoff")

    # A release downloaded before the cutoff can become available later after lag.
    available_at = pd.to_datetime(macro["available_at"])
    if available_at.isna().any():
        raise ValueError("Macro data has invalid available_at values")
    macro = macro.loc[available_at <= cutoff]

    _, usable, symbols = _prepare_features(
        market,
        macro,
        feature_columns=feature_columns,
        benchmark_symbol=benchmark_symbol,
    )
    if symbols != sorted(expected_symbols):
        raise ValueError("Downloaded symbols do not match the configured universe")

    train = usable.loc[
        usable["timestamp"].between(boundaries["train_start"], boundaries["train_end"])
    ]
    validation = usable.loc[
        usable["timestamp"].between(boundaries["validation_start"], cutoff)
    ]
    if train.empty or validation.empty:
        raise ValueError("Development training and validation splits must both contain data")

    scaler = FeatureStandardizer(feature_columns).fit(train)
    frames = {
        "development_train": scaler.transform(train),
        "development_validation": scaler.transform(validation),
    }
    for name, frame in frames.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False)
    scaler.save(output_dir / "development_scaler.json")
    return frames


def build_research_dataset(
    market: pd.DataFrame,
    macro: pd.DataFrame | None,
    *,
    feature_columns: list[str],
    train_start: str,
    train_end: str,
    validation_start: str,
    validation_end: str,
    test_start: str,
    test_end: str,
    output_dir: Path,
    benchmark_symbol: str = "SPY",
) -> dict[str, pd.DataFrame]:
    """Build causal research splits and fit scalers without test leakage."""
    boundaries = validate_split_boundaries(
        train_start=train_start,
        train_end=train_end,
        validation_start=validation_start,
        validation_end=validation_end,
        test_start=test_start,
        test_end=test_end,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    engineered, usable, expected_symbols = _prepare_features(
        market,
        macro,
        feature_columns=feature_columns,
        benchmark_symbol=benchmark_symbol,
    )

    train = usable[
        (usable["timestamp"] >= boundaries["train_start"])
        & (usable["timestamp"] <= boundaries["train_end"])
    ].copy()
    validation = usable[
        (usable["timestamp"] >= boundaries["validation_start"])
        & (usable["timestamp"] <= boundaries["validation_end"])
    ].copy()
    test = usable[
        (usable["timestamp"] >= boundaries["test_start"])
        & (usable["timestamp"] <= boundaries["test_end"])
    ].copy()
    pretest = usable[
        (usable["timestamp"] >= boundaries["train_start"])
        & (usable["timestamp"] <= boundaries["validation_end"])
    ].copy()

    if train.empty or validation.empty or test.empty or pretest.empty:
        raise ValueError("Research split is empty")

    development_scaler = FeatureStandardizer(
        feature_columns
    ).fit(train)
    final_scaler = FeatureStandardizer(
        feature_columns
    ).fit(pretest)

    development_train = development_scaler.transform(train)
    development_validation = development_scaler.transform(validation)
    final_pretest = final_scaler.transform(pretest)
    final_test = final_scaler.transform(test)

    frames = {
        "engineered": engineered,
        "development_train": development_train,
        "development_validation": development_validation,
        "final_pretest": final_pretest,
        "final_test": final_test,
    }

    for name, frame in frames.items():
        frame.to_csv(
            output_dir / f"{name}.csv",
            index=False,
        )

    development_scaler.save(
        output_dir / "development_scaler.json"
    )
    final_scaler.save(
        output_dir / "final_scaler.json"
    )

    manifest = {
        "feature_columns": list(feature_columns),
        "symbols": expected_symbols,
        "benchmark_symbol": benchmark_symbol,
        "first_usable_timestamp": str(
            usable["timestamp"].min().date()
        ),
        "development_train_start": str(
            train["timestamp"].min().date()
        ),
        "development_train_end": str(
            train["timestamp"].max().date()
        ),
        "validation_start": str(
            validation["timestamp"].min().date()
        ),
        "validation_end": str(
            validation["timestamp"].max().date()
        ),
        "test_start": str(
            test["timestamp"].min().date()
        ),
        "test_end": str(
            test["timestamp"].max().date()
        ),
        "development_train_timestamps": int(
            train["timestamp"].nunique()
        ),
        "validation_timestamps": int(
            validation["timestamp"].nunique()
        ),
        "pretest_timestamps": int(
            pretest["timestamp"].nunique()
        ),
        "test_timestamps": int(
            test["timestamp"].nunique()
        ),
        "test_rows": int(len(test)),
        "test_used_to_fit_scaler": False,
    }

    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(
            manifest,
            indent=2,
        ),
        encoding="utf_8",
    )

    return frames
