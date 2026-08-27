from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rl_trading.baselines.buy_and_hold import (
    run_buy_and_hold,
)
from rl_trading.baselines.equal_weight import (
    run_equal_weight,
)
from rl_trading.baselines.mean_variance import (
    run_mean_variance,
)
from rl_trading.baselines.momentum import (
    run_momentum,
)
from rl_trading.baselines.risk_parity import (
    run_risk_parity,
)
from rl_trading.evaluation.benchmark import (
    compare_results,
)


@pytest.mark.baseline
@pytest.mark.evaluation
@pytest.mark.integration
def test_all_baselines_flow_into_common_evaluation(
    baseline_market_data: pd.DataFrame,
) -> None:
    results = {
        "buy_and_hold": run_buy_and_hold(
            baseline_market_data,
            transaction_cost_rate=0.001,
            slippage_rate=0.0005,
        ),
        "equal_weight": run_equal_weight(
            baseline_market_data,
            transaction_cost_rate=0.001,
            slippage_rate=0.0005,
        ),
        "momentum": run_momentum(
            baseline_market_data,
            lookback=5,
            transaction_cost_rate=0.001,
            slippage_rate=0.0005,
        ),
        "mean_variance": run_mean_variance(
            baseline_market_data,
            lookback=5,
            transaction_cost_rate=0.001,
            slippage_rate=0.0005,
        ),
        "risk_parity": run_risk_parity(
            baseline_market_data,
            lookback=5,
            transaction_cost_rate=0.001,
            slippage_rate=0.0005,
        ),
    }

    comparison = compare_results(
        results,
        periods_per_year=252,
    )

    assert len(
        comparison
    ) == 5

    assert set(
        comparison[
            "strategy_name"
        ]
    ) == set(
        results
    )

    assert np.isfinite(
        comparison[
            "total_return"
        ]
    ).all()

    assert np.isfinite(
        comparison[
            "maximum_drawdown"
        ]
    ).all()

    assert (
        comparison[
            "transaction_costs"
        ] >= 0.0
    ).all()