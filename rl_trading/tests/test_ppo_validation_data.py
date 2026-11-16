from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rl_trading.data.sources import fred_source, market_source


PREPARER = Path(__file__).resolve().parents[1] / "scripts" / "prepare_ppo_validation_data.py"


@pytest.fixture
def preparer(monkeypatch):
    spec = importlib.util.spec_from_file_location("prepare_ppo_validation_data", PREPARER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "load_environment_file", lambda *args, **kwargs: None)
    monkeypatch.setenv("ALPACA_API_KEY_ID", "fake-test-key")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "fake-test-secret")
    monkeypatch.setenv("FRED_API_KEY", "fake-test-key")
    monkeypatch.setenv("ALPACA_DATA_FEED", "sip")
    return module


def _mock_market(params, *, dates):
    bars = {}
    indices = np.arange(len(dates))
    base_prices = 100 + indices * 0.02 + np.sin(indices / 4)
    for offset, symbol in enumerate(params["symbols"].split(",")):
        bars[symbol] = [
            {
                "t": f"{timestamp.date()}T05:00:00Z",
                "o": close - 0.1,
                "h": close + 0.5,
                "l": close - 0.5,
                "c": close,
                "v": 1000 + index,
            }
            for index, (timestamp, close) in enumerate(zip(dates, base_prices + offset))
        ]
    return {"bars": bars}


def test_validation_preparation_requests_only_pre_holdout_data(
    preparer, monkeypatch, tmp_path
):
    market_dates = pd.bdate_range("2016-01-01", "2024-12-31")
    macro_windows = []

    def market_request(url, *, headers, params):
        assert params["start"] == "2016-01-01"
        assert params["end"] == "2024-12-31T23:59:59Z"
        assert params["feed"] == "sip"
        return _mock_market(params, dates=market_dates)

    def macro_request(url, *, params):
        assert params["observation_start"] == "2016-01-01"
        assert params["observation_end"] == "2024-12-31"
        assert params["realtime_end"] <= "2024-12-31"
        macro_windows.append(params["realtime_end"])
        return {
            "observations": [
                {"date": date, "realtime_start": date, "value": str(value)}
                for date, value in [("2016-01-01", 1), ("2023-01-01", 9), ("2024-12-31", 90)]
                if params["realtime_start"] <= date <= params["realtime_end"]
            ]
        }

    monkeypatch.setattr(market_source, "get_json", market_request)
    monkeypatch.setattr(fred_source, "get_json", macro_request)
    output = tmp_path / "development"

    assert preparer.main(["--output-dir", str(output)]) == 0

    assert max(macro_windows) == "2024-12-31"
    assert {path.name for path in output.iterdir()} == {
        "development_train.csv",
        "development_validation.csv",
        "development_scaler.json",
        "dataset_manifest.json",
        "raw",
    }
    manifest = json.loads((output / "dataset_manifest.json").read_text())
    assert manifest["source"]["market_feed"] == "sip"
    assert manifest["validation_cutoff"] == "2024-12-31"
    assert len(manifest["feature_columns"]) == 29
    assert len(manifest["symbols"]) == 10
    assert (output / "raw" / "market" / "market_metadata.json").is_file()
    assert (output / "raw" / "macro" / "macro_initial_releases.csv").is_file()

    train = pd.read_csv(output / "development_train.csv", parse_dates=["timestamp"])
    validation = pd.read_csv(
        output / "development_validation.csv", parse_dates=["timestamp"]
    )
    assert train["timestamp"].max() <= pd.Timestamp("2022-12-31")
    assert validation["timestamp"].min() >= pd.Timestamp("2023-01-01")
    assert validation["timestamp"].max() == pd.Timestamp("2024-12-31")
    for frame in (train, validation):
        assert (frame.groupby("timestamp")["symbol"].nunique() == 10).all()

    scaler = json.loads((output / "development_scaler.json").read_text())
    assert scaler["mean"]["DFF"] == pytest.approx(1)
    assert train["DFF"].eq(0).all()
    assert validation.loc[validation["timestamp"] == "2024-12-31", "DFF"].eq(8).all()


def test_existing_output_is_refused_before_environment_or_download(
    preparer, monkeypatch, tmp_path
):
    def unexpected(*args, **kwargs):
        pytest.fail("The output directory must be rejected before any setup")

    monkeypatch.setattr(preparer, "load_environment_file", unexpected)
    marker = tmp_path / "existing.csv"
    marker.write_text("preserved")

    with pytest.raises(FileExistsError, match="Choose a new output directory"):
        preparer.prepare_validation_data(tmp_path)

    assert marker.read_text() == "preserved"


@pytest.mark.parametrize(
    ("provider", "error"),
    [
        ("alpaca", "Alpaca returned market data outside the requested dates"),
        ("fred", "FRED returned initial_release_at outside the requested dates"),
    ],
)
def test_provider_data_outside_requested_dates_cannot_be_used(
    preparer, monkeypatch, tmp_path, provider, error
):
    market_date = "2025-01-01" if provider == "alpaca" else "2024-12-31"
    monkeypatch.setattr(
        market_source,
        "get_json",
        lambda url, headers, params: _mock_market(
            params, dates=[pd.Timestamp(market_date)]
        ),
    )

    def macro_request(url, *, params):
        assert provider == "fred"
        return {"observations": [
            {"date": "2024-12-31", "realtime_start": "2025-01-01", "value": "1"}
        ]}

    monkeypatch.setattr(fred_source, "get_json", macro_request)
    output = tmp_path / "development"
    with pytest.raises(ValueError, match=error):
        preparer.prepare_validation_data(output)

    assert not list(output.glob("*.csv"))
    assert not (output / "dataset_manifest.json").exists()
