from __future__ import annotations

import json

import numpy as np
import pandas as pd

from rl_trading.data.dataset import build_research_dataset


def _market_data() -> pd.DataFrame:
    dates = pd.date_range(
        "2019-01-01",
        periods=1600,
        freq="D",
    )
    rows = []
    for index, timestamp in enumerate(dates):
        for symbol, base in [
            ("SPY", 100.0),
            ("QQQ", 150.0),
        ]:
            close = (
                base
                + index * 0.05
                + np.sin(index / 11.0)
            )
            rows.append(
                {
                    "timestamp": timestamp,
                    "symbol": symbol,
                    "open": close - 0.1,
                    "high": close + 0.5,
                    "low": close - 0.5,
                    "close": close,
                    "volume": 1000.0 + index,
                }
            )
    return pd.DataFrame(rows)


def _macro_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "available_at": [
                pd.Timestamp("2019-01-01")
            ],
            "DFF": [1.0],
            "DGS10": [2.0],
            "UNRATE": [4.0],
            "CPIAUCSL": [250.0],
            "INDPRO": [100.0],
        }
    )


def _build(
    market: pd.DataFrame,
    tmp_path,
):
    return build_research_dataset(
        market,
        _macro_data(),
        feature_columns=[
            "return_1d",
            "price_vs_sma20",
            "volatility_10d",
            "rsi_14",
            "corr_spy_20d",
            "DFF",
            "yield_spread",
        ],
        train_start="2019-01-01",
        train_end="2021-12-31",
        validation_start="2022-01-01",
        validation_end="2022-12-31",
        test_start="2023-01-01",
        test_end=str(
            market["timestamp"].max().date()
        ),
        output_dir=tmp_path,
    )


def test_dataset_never_fits_scaler_on_test(
    tmp_path,
) -> None:
    frames = _build(
        _market_data(),
        tmp_path,
    )
    manifest = json.loads(
        (
            tmp_path / "dataset_manifest.json"
        ).read_text(encoding="utf_8")
    )

    assert manifest["test_used_to_fit_scaler"] is False
    assert not frames["final_test"].empty
    assert (
        frames["development_train"]["timestamp"].min()
        >= pd.Timestamp("2019-01-01")
    )


def test_dataset_keeps_only_complete_symbol_cross_sections(
    tmp_path,
) -> None:
    market = _market_data()
    removed_timestamp = pd.Timestamp("2020-09-01")
    market = market[
        ~(
            (market["timestamp"] == removed_timestamp)
            & (market["symbol"] == "QQQ")
        )
    ].copy()

    frames = _build(
        market,
        tmp_path,
    )

    for name in [
        "development_train",
        "development_validation",
        "final_pretest",
        "final_test",
    ]:
        frame = frames[name]
        if removed_timestamp in set(frame["timestamp"]):
            raise AssertionError(
                f"Incomplete timestamp survived in {name}"
            )
        counts = frame.groupby("timestamp")[
            "symbol"
        ].nunique()
        assert (counts == 2).all()
