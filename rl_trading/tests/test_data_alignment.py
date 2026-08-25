from __future__ import annotations

import pandas as pd
import pytest

from rl_trading.data.aligner import align_sources


@pytest.mark.regression
def test_macro_value_is_hidden_before_release() -> None:
    market = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2026-01-01",
                    "2026-01-02",
                    "2026-01-03",
                ]
            ),
            "symbol": [
                "SPY",
                "SPY",
                "SPY",
            ],
            "close": [
                100.0,
                101.0,
                102.0,
            ],
        }
    )

    macro = pd.DataFrame(
        {
            "available_at": pd.to_datetime(
                [
                    "2026-01-02",
                ]
            ),
            "fed_funds": [
                4.25,
            ],
        }
    )

    aligned = align_sources(
        market,
        macro=macro,
    )

    first = aligned.loc[
        aligned["timestamp"]
        == pd.Timestamp("2026-01-01"),
        "fed_funds",
    ].iloc[0]

    second = aligned.loc[
        aligned["timestamp"]
        == pd.Timestamp("2026-01-02"),
        "fed_funds",
    ].iloc[0]

    assert pd.isna(first)
    assert second == 4.25


@pytest.mark.contract
def test_macro_alignment_requires_availability_time() -> None:
    market = pd.DataFrame(
        {
            "timestamp": [
                "2026-01-01",
            ],
            "symbol": [
                "SPY",
            ],
            "close": [
                100.0,
            ],
        }
    )

    macro = pd.DataFrame(
        {
            "fed_funds": [
                4.25,
            ],
        }
    )

    with pytest.raises(
        ValueError,
        match="available_at",
    ):
        align_sources(
            market,
            macro=macro,
        )
