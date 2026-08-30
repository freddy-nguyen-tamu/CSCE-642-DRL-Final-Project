from __future__ import annotations

import pandas as pd
import pytest

from rl_trading.evaluation.statistics import (
    evaluate_outperformance,
)


def history(
    base_return: float,
    periods: int = 160,
    *,
    start: str = "2025-01-01",
) -> pd.DataFrame:
    value = 100.0
    rows = [
        {
            "timestamp": pd.Timestamp(start),
            "portfolio_value": value,
        }
    ]
    pattern = [
        -0.0008,
        0.0002,
        0.0009,
        -0.0003,
        0.0005,
    ]
    for index in range(1, periods):
        rate = (
            base_return
            + pattern[index % len(pattern)]
        )
        value *= 1.0 + rate
        rows.append(
            {
                "timestamp": (
                    pd.Timestamp(start)
                    + pd.to_timedelta(index, unit="D")
                ),
                "portfolio_value": value,
            }
        )
    return pd.DataFrame(rows)


def test_strong_rl_outperformance_is_supported() -> None:
    result = evaluate_outperformance(
        "ppo",
        [
            history(0.0021),
            history(0.0020),
            history(0.0022),
            history(0.0021),
            history(0.00205),
        ],
        history(0.001),
        samples=300,
        block_size=10,
        seed=1,
    )

    assert result["supported"] is True
    assert all(result["checks"].values())
    assert result["seed_count"] == 5


def test_weak_rl_outperformance_is_not_supported() -> None:
    result = evaluate_outperformance(
        "ppo",
        [history(0.0005)] * 5,
        history(0.001),
        samples=300,
        block_size=10,
        seed=1,
    )

    assert result["supported"] is False


def test_outperformance_requires_identical_test_dates() -> None:
    with pytest.raises(
        ValueError,
        match="identical evaluation timestamps",
    ):
        evaluate_outperformance(
            "ppo",
            [history(0.002, start="2025-01-02")],
            history(0.001, start="2025-01-01"),
            samples=50,
            block_size=10,
            seed=1,
        )
