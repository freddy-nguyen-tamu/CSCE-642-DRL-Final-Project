from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rl_trading.features.momentum import (
    add_momentum_features,
)
from rl_trading.features.pipeline import (
    build_features,
)
from rl_trading.features.returns import (
    add_return_features,
)
from rl_trading.features.volatility import (
    add_volatility_features,
)


@pytest.mark.unit
def test_one_day_return_matches_expected_value() -> None:
    data = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2026-01-01",
                    "2026-01-02",
                ]
            ),
            "symbol": [
                "SPY",
                "SPY",
            ],
            "close": [
                100.0,
                110.0,
            ],
        }
    )

    result = add_return_features(data)

    assert np.isclose(
        result.loc[1, "return_1d"],
        0.10,
    )


@pytest.mark.regression
def test_returns_do_not_cross_symbols() -> None:
    data = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2026-01-01",
                    "2026-01-02",
                    "2026-01-01",
                    "2026-01-02",
                ]
            ),
            "symbol": [
                "SPY",
                "SPY",
                "QQQ",
                "QQQ",
            ],
            "close": [
                100.0,
                110.0,
                200.0,
                180.0,
            ],
        }
    )

    result = add_return_features(data)

    spy = result.loc[
        result["symbol"] == "SPY",
        "return_1d",
    ].dropna()

    qqq = result.loc[
        result["symbol"] == "QQQ",
        "return_1d",
    ].dropna()

    assert np.isclose(
        spy.iloc[0],
        0.10,
    )

    assert np.isclose(
        qqq.iloc[0],
        -0.10,
    )


@pytest.mark.unit
def test_momentum_uses_trailing_window(
    long_market_data: pd.DataFrame,
) -> None:
    result = add_momentum_features(
        long_market_data
    )

    first_spy = result.loc[
        result["symbol"] == "SPY"
    ].reset_index(drop=True)

    assert pd.isna(
        first_spy.loc[
            18,
            "price_vs_sma20",
        ]
    )

    assert np.isfinite(
        first_spy.loc[
            19,
            "price_vs_sma20",
        ]
    )


@pytest.mark.unit
def test_volatility_uses_trailing_window(
    long_market_data: pd.DataFrame,
) -> None:
    result = add_volatility_features(
        long_market_data
    )

    spy = result.loc[
        result["symbol"] == "SPY"
    ].reset_index(drop=True)

    assert pd.isna(
        spy.loc[
            9,
            "volatility_10d",
        ]
    )

    assert np.isfinite(
        spy.loc[
            10,
            "volatility_10d",
        ]
    )


@pytest.mark.integration
def test_feature_pipeline_adds_baseline_columns(
    long_market_data: pd.DataFrame,
) -> None:
    result = build_features(
        long_market_data
    )

    expected = {
        "return_1d",
        "return_5d",
        "return_20d",
        "price_vs_sma20",
        "price_vs_sma50",
        "price_vs_sma200",
        "volatility_10d",
        "volatility_20d",
        "volatility_60d",
    }

    assert expected.issubset(
        result.columns
    )
