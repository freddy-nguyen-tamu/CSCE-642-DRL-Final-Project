from __future__ import annotations

import pandas as pd
import pytest

from rl_trading.data.cleaner import (
    clean_market_data,
)


@pytest.mark.unit
def test_cleaner_sorts_market_rows(
    small_market_data: pd.DataFrame,
) -> None:
    shuffled = small_market_data.sample(
        frac=1.0,
        random_state=7,
    )

    cleaned = clean_market_data(
        shuffled
    )

    expected = cleaned.sort_values(
        ["timestamp", "symbol"],
        kind="stable",
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        cleaned,
        expected,
    )


@pytest.mark.regression
def test_cleaner_removes_exact_duplicates(
    small_market_data: pd.DataFrame,
) -> None:
    duplicated = pd.concat(
        [
            small_market_data,
            small_market_data.iloc[[0]],
        ],
        ignore_index=True,
    )

    cleaned = clean_market_data(
        duplicated
    )

    assert len(cleaned) == len(
        small_market_data
    )


@pytest.mark.data_quality
def test_cleaner_rejects_conflicting_duplicates(
    small_market_data: pd.DataFrame,
) -> None:
    conflicting = small_market_data.iloc[[0]].copy()
    conflicting["close"] = (
        conflicting["close"] + 0.5
    )
    conflicting["high"] = (
        conflicting["high"] + 0.5
    )

    data = pd.concat(
        [
            small_market_data,
            conflicting,
        ],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate",
    ):
        clean_market_data(data)
