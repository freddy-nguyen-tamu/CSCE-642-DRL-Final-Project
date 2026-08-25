from __future__ import annotations

import pandas as pd
import pytest

from rl_trading.data.splitter import (
    chronological_split,
)


@pytest.mark.unit
def test_chronological_split_has_no_overlap(
    small_market_data: pd.DataFrame,
) -> None:
    train, validation, test = chronological_split(
        small_market_data,
        train_end="2026-01-02",
        validation_end="2026-01-04",
    )

    assert train["timestamp"].max() <= pd.Timestamp(
        "2026-01-02"
    )

    assert validation["timestamp"].min() > pd.Timestamp(
        "2026-01-02"
    )

    assert validation["timestamp"].max() <= pd.Timestamp(
        "2026-01-04"
    )

    assert test["timestamp"].min() > pd.Timestamp(
        "2026-01-04"
    )


@pytest.mark.negative
def test_chronological_split_rejects_bad_boundaries(
    small_market_data: pd.DataFrame,
) -> None:
    with pytest.raises(
        ValueError,
        match="train_end",
    ):
        chronological_split(
            small_market_data,
            train_end="2026-01-04",
            validation_end="2026-01-03",
        )
