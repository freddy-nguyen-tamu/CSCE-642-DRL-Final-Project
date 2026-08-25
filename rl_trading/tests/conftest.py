from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def small_market_data() -> pd.DataFrame:
    """Create deterministic market rows and avoid external data."""
    dates = pd.date_range(
        "2026-01-01",
        periods=5,
        freq="D",
    )

    rows = []

    for index, timestamp in enumerate(dates):
        spy_open = 100.0 + index
        qqq_open = 200.0 + 2.0 * index

        rows.extend(
            [
                {
                    "timestamp": timestamp,
                    "symbol": "SPY",
                    "open": spy_open,
                    "high": spy_open + 2.0,
                    "low": spy_open - 1.0,
                    "close": spy_open + 1.0,
                    "volume": 1000.0 + index,
                },
                {
                    "timestamp": timestamp,
                    "symbol": "QQQ",
                    "open": qqq_open,
                    "high": qqq_open + 3.0,
                    "low": qqq_open - 1.0,
                    "close": qqq_open + 2.0,
                    "volume": 2000.0 + index,
                },
            ]
        )

    return pd.DataFrame(rows)


@pytest.fixture
def long_market_data() -> pd.DataFrame:
    """Create enough deterministic rows for trailing windows."""
    dates = pd.date_range(
        "2026-01-01",
        periods=80,
        freq="D",
    )

    rows = []

    for index, timestamp in enumerate(dates):
        for symbol, base, slope in [
            ("SPY", 100.0, 0.50),
            ("QQQ", 200.0, 0.80),
        ]:
            open_price = base + slope * index
            close_price = open_price + 1.0

            rows.append(
                {
                    "timestamp": timestamp,
                    "symbol": symbol,
                    "open": open_price,
                    "high": close_price + 1.0,
                    "low": open_price - 1.0,
                    "close": close_price,
                    "volume": 1000.0 + index,
                }
            )

    return pd.DataFrame(rows)


@pytest.fixture
def environment_config() -> dict:
    """Create deterministic environment settings."""
    return {
        "initial_cash": 100000.0,
        "transaction_cost_rate": 0.001,
        "slippage_rate": 0.0005,
        "turnover_penalty": 0.001,
        "drawdown_penalty": 0.001,
        "feature_columns": ["close"],
    }
