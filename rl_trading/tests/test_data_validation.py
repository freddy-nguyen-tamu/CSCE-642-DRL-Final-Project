from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rl_trading.data.validator import (
    validate_market_data,
)


@pytest.mark.data_quality
def test_valid_market_data_passes(
    small_market_data: pd.DataFrame,
) -> None:
    validate_market_data(
        small_market_data
    )


@pytest.mark.data_quality
def test_missing_market_column_fails(
    small_market_data: pd.DataFrame,
) -> None:
    invalid = small_market_data.drop(
        columns=["volume"]
    )

    with pytest.raises(
        ValueError,
        match="Missing market columns",
    ):
        validate_market_data(invalid)


@pytest.mark.data_quality
def test_empty_market_data_fails() -> None:
    with pytest.raises(
        ValueError,
        match="empty",
    ):
        validate_market_data(
            pd.DataFrame()
        )


@pytest.mark.data_quality
def test_duplicate_market_key_fails(
    small_market_data: pd.DataFrame,
) -> None:
    duplicate = pd.concat(
        [
            small_market_data,
            small_market_data.iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate",
    ):
        validate_market_data(
            duplicate
        )


@pytest.mark.data_quality
def test_nonfinite_price_fails(
    small_market_data: pd.DataFrame,
) -> None:
    invalid = small_market_data.copy()
    invalid.loc[0, "close"] = np.inf

    with pytest.raises(
        ValueError,
        match="nonfinite",
    ):
        validate_market_data(invalid)


@pytest.mark.data_quality
def test_inconsistent_high_fails(
    small_market_data: pd.DataFrame,
) -> None:
    invalid = small_market_data.copy()
    invalid.loc[0, "high"] = (
        invalid.loc[0, "close"] - 1.0
    )

    with pytest.raises(
        ValueError,
        match="High price",
    ):
        validate_market_data(invalid)
