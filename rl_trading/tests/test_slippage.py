from __future__ import annotations

import numpy as np
import pytest

from rl_trading.environments.slippage import (
    apply_slippage,
)


@pytest.mark.unit
def test_slippage_worsens_buy_and_sell_prices() -> None:
    prices = np.array(
        [
            100.0,
            100.0,
            100.0,
        ]
    )

    directions = np.array(
        [
            1.0,
            -1.0,
            0.0,
        ]
    )

    adjusted = apply_slippage(
        prices,
        directions,
        0.01,
    )

    np.testing.assert_allclose(
        adjusted,
        np.array(
            [
                101.0,
                99.0,
                100.0,
            ]
        ),
    )


@pytest.mark.negative
def test_negative_slippage_rate_fails() -> None:
    with pytest.raises(
        ValueError,
        match="nonnegative",
    ):
        apply_slippage(
            np.array([100.0]),
            np.array([1.0]),
            -0.01,
        )
