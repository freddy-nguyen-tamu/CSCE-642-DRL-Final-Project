from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rl_trading.features.returns import (
    add_return_features,
)


@pytest.mark.regression
def test_future_price_change_does_not_change_past_features() -> None:
    original = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2026-01-01",
                periods=4,
                freq="D",
            ),
            "symbol": [
                "SPY",
                "SPY",
                "SPY",
                "SPY",
            ],
            "close": [
                100.0,
                101.0,
                102.0,
                103.0,
            ],
        }
    )

    changed_future = original.copy()
    changed_future.loc[
        3,
        "close",
    ] = 10000.0

    original_features = add_return_features(
        original
    )

    changed_features = add_return_features(
        changed_future
    )

    np.testing.assert_allclose(
        original_features.loc[
            :2,
            "return_1d",
        ].to_numpy(),
        changed_features.loc[
            :2,
            "return_1d",
        ].to_numpy(),
        equal_nan=True,
    )
