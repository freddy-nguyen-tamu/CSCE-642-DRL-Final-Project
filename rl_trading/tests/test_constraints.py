from __future__ import annotations

import numpy as np
import pytest

from rl_trading.environments.constraints import (
    normalize_long_only_weights,
)


@pytest.mark.unit
def test_long_only_weights_sum_to_one() -> None:
    weights = normalize_long_only_weights(
        np.array(
            [
                -1.0,
                0.0,
                2.0,
            ]
        )
    )

    assert np.isclose(
        weights.sum(),
        1.0,
    )

    assert np.all(
        weights >= 0.0
    )


@pytest.mark.regression
def test_softmax_is_stable_for_large_actions() -> None:
    weights = normalize_long_only_weights(
        np.array(
            [
                10000.0,
                9999.0,
            ]
        )
    )

    assert np.isfinite(weights).all()
    assert np.isclose(
        weights.sum(),
        1.0,
    )


@pytest.mark.negative
def test_empty_action_fails() -> None:
    with pytest.raises(
        ValueError,
        match="empty",
    ):
        normalize_long_only_weights(
            np.array([])
        )
