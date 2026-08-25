from __future__ import annotations

import numpy as np
import pytest

from rl_trading.environments.execution import (
    rebalance_portfolio,
)


@pytest.mark.unit
def test_rebalance_matches_target_values() -> None:
    holdings = rebalance_portfolio(
        current_value=1000.0,
        current_holdings=np.array(
            [
                0.0,
                0.0,
            ]
        ),
        prices=np.array(
            [
                100.0,
                50.0,
            ]
        ),
        target_weights=np.array(
            [
                0.5,
                0.5,
            ]
        ),
    )

    np.testing.assert_allclose(
        holdings,
        np.array(
            [
                5.0,
                10.0,
            ]
        ),
    )


@pytest.mark.negative
def test_rebalance_rejects_weights_that_do_not_sum_to_one() -> None:
    with pytest.raises(
        ValueError,
        match="sum to one",
    ):
        rebalance_portfolio(
            current_value=1000.0,
            current_holdings=np.array(
                [
                    0.0,
                    0.0,
                ]
            ),
            prices=np.array(
                [
                    100.0,
                    50.0,
                ]
            ),
            target_weights=np.array(
                [
                    0.4,
                    0.4,
                ]
            ),
        )
