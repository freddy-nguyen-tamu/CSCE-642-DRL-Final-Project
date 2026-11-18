from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from requests import RequestException

from rl_trading.data.dataset import _prepare_features
from rl_trading.data.sources.fred_source import fetch_macro_data
from rl_trading.data.sources.http import get_json
from rl_trading.data.sources.market_source import _credentials, fetch_market_data
from rl_trading.features.scaling import FeatureStandardizer
from rl_trading.utils.runtime import load_environment_file


CALENDAR_URL = "https://paper-api.alpaca.markets/v2/calendar"


def _require_panel(frame: pd.DataFrame, dates: pd.DatetimeIndex, symbols: list[str], label: str) -> None:
    actual = pd.MultiIndex.from_frame(frame[["timestamp", "symbol"]])
    expected = pd.MultiIndex.from_product([dates, symbols])
    if actual.has_duplicates or not actual.sort_values().equals(expected.sort_values()):
        missing = expected.difference(actual)
        extra = actual.difference(expected)
        raise ValueError(f"{label}: {len(missing)} missing and {len(extra)} extra ETF sessions, "
                         f"duplicate rows: {actual.duplicated().sum()}")


def _read_bridge(pretest_market: Path, cutoff: pd.Timestamp) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    pretest = pd.read_csv(pretest_market, parse_dates=["timestamp"])
    sessions = pd.DatetimeIndex(pretest["timestamp"].unique()).sort_values()
    if len(sessions) < 61 or sessions[-1] != cutoff:
        raise ValueError("Frozen market history does not reach the scoring anchor")
    return pretest, sessions[-61:]


def acquire_sip_holdout(
    manifest: dict,
    files: dict[str, Path],
    output_dir: Path,
    *,
    env_file: Path,
) -> None:
    """Save provider data after the evaluator verifies the study freeze."""
    protocol = manifest["protocol"]
    cutoff = pd.Timestamp(protocol["pretest_end"])
    start = pd.Timestamp(protocol["test_start"])
    end = pd.Timestamp(protocol["test_end"])
    _, overlap = _read_bridge(files["pretest_market"], cutoff)
    load_environment_file(env_file, override=False)

    try:
        calendar = get_json(
            CALENDAR_URL,
            headers=_credentials(),
            params={"start": start.date().isoformat(), "end": end.date().isoformat(),
                    "date_type": "TRADING"},
        )
        pd.DataFrame(calendar).to_csv(output_dir / "holdout_calendar.csv", index=False)
        fetch_market_data(
            protocol["symbols"],
            overlap[0].date().isoformat(),
            f"{end.date().isoformat()}T23:59:59Z",
            output_dir / "market",
            feed=protocol["feed"],
            adjustment=protocol["adjustment"],
        )
        fetch_macro_data(
            protocol["macro_series"],
            protocol["pretest_start"],
            protocol["test_end"],
            output_dir / "macro",
            release_lag_business_days=protocol["macro_release_lag_business_days"],
            realtime_start_date=protocol["test_start"],
        )
    except RequestException as exc:
        # A connection exception can include a URL with the FRED API key.
        code = exc.response.status_code if exc.response is not None else None
        status = f" (HTTP {code})" if code is not None else ""
        raise RuntimeError(f"Holdout data provider request failed{status}: {type(exc).__name__}") from None


def prepare_sip_holdout(manifest: dict, files: dict[str, Path], data_dir: Path) -> pd.DataFrame:
    """Validate the pinned source files and apply the frozen preprocessing."""
    protocol = manifest["protocol"]
    cutoff = pd.Timestamp(protocol["pretest_end"])
    start = pd.Timestamp(protocol["test_start"])
    end = pd.Timestamp(protocol["test_end"])
    symbols = protocol["symbols"]
    environment = protocol["environment"]
    pretest, overlap = _read_bridge(files["pretest_market"], cutoff)
    calendar = pd.read_csv(data_dir / "holdout_calendar.csv", parse_dates=["date"])
    dates = pd.DatetimeIndex(calendar["date"])
    if (
        len(dates) < protocol["bootstrap"]["block_size"]
        or dates.hasnans
        or dates.has_duplicates
        or not dates.is_monotonic_increasing
        or dates[0] < start
        or dates[-1] != end
    ):
        raise ValueError("Alpaca returned an incomplete or unsorted holdout calendar")

    downloaded = pd.read_csv(data_dir / "market" / "market.csv", parse_dates=["timestamp"])
    _require_panel(downloaded, overlap.append(dates), symbols, "SIP market data")
    keys = ["timestamp", "symbol"]
    price_columns = ["open", "high", "low", "close"]
    frozen_prices = pretest.loc[pretest["timestamp"].isin(overlap)].sort_values(keys)
    current_prices = downloaded.loc[downloaded["timestamp"].isin(overlap)].sort_values(keys)
    if not np.allclose(
        frozen_prices[price_columns], current_prices[price_columns], rtol=1e-9, atol=1e-10
    ):
        raise ValueError("Adjusted SIP prices changed in the pretest overlap")

    macro_dir = data_dir / "macro"
    releases = pd.read_csv(macro_dir / "macro_initial_releases.csv", parse_dates=["initial_release_at"])
    if (
        set(releases["series_id"]) != set(protocol["macro_series"])
        or not releases["initial_release_at"].between(start, end).all()
    ):
        raise ValueError("Unexpected FRED initial release coverage in the holdout")
    prior_macro = pd.read_csv(files["pretest_macro"], parse_dates=["available_at"])
    new_macro = pd.read_csv(macro_dir / "macro.csv", parse_dates=["available_at"])
    macro = pd.concat((prior_macro, new_macro), ignore_index=True).sort_values("available_at")
    if macro["available_at"].duplicated().any():
        raise ValueError("Frozen and holdout FRED availability dates overlap")
    macro = macro.ffill()
    market = pd.concat((pretest, downloaded.loc[downloaded["timestamp"] >= start]), ignore_index=True)
    _, usable, _ = _prepare_features(
        market,
        macro,
        feature_columns=environment["feature_columns"],
        benchmark_symbol=environment["benchmark_symbol"],
    )
    scoring = usable.loc[usable["timestamp"] >= cutoff].copy()
    _require_panel(scoring, pd.DatetimeIndex([cutoff]).append(dates), symbols, "Holdout features")
    return FeatureStandardizer.load(files["pretest_scaler"]).transform(scoring)
