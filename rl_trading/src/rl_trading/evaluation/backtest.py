from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def run_agent_backtest(
    agent: Any,
    environment: Any,
    *,
    strategy_name: str | None = None,
) -> pd.DataFrame:
    """Backtest an agent and use deterministic prediction."""
    observation, reset_info = (
        environment.reset()
    )

    name = (
        strategy_name
        or type(agent).__name__
    )

    rows = [
        {
            "timestamp": reset_info[
                "timestamp"
            ],
            "portfolio_value": float(
                reset_info[
                    "portfolio_value"
                ]
            ),
            "cash": float(
                reset_info.get(
                    "cash",
                    environment.initial_cash,
                )
            ),
            "turnover": 0.0,
            "transaction_cost": 0.0,
            "drawdown": 0.0,
            "strategy_name": name,
            "benchmark_return": np.nan,
        }
    ]

    terminated = False
    truncated = False

    while (
        not terminated
        and not truncated
    ):
        action = np.asarray(
            agent.predict(
                observation
            ),
            dtype=np.float32,
        )

        (
            observation,
            _,
            terminated,
            truncated,
            info,
        ) = environment.step(
            action
        )

        row = {
            "timestamp": info[
                "timestamp"
            ],
            "portfolio_value": float(
                info[
                    "portfolio_value"
                ]
            ),
            "cash": float(
                info["cash"]
            ),
            "turnover": float(
                info["turnover"]
            ),
            "transaction_cost": float(
                info[
                    "transaction_cost"
                ]
            ),
            "drawdown": float(
                info[
                    "drawdown"
                ]
            ),
            "strategy_name": name,
            "benchmark_return": float(info.get("benchmark_return", np.nan)),
            "target_cash_weight": float(info.get("target_cash_weight", np.nan)),
        }

        weights = info.get(
            "weights"
        )

        symbols = getattr(
            environment,
            "symbols",
            [],
        )

        if (
            weights is not None
            and len(weights)
            == len(symbols)
        ):
            for index, symbol in enumerate(
                symbols
            ):
                row[
                    f"weight_{symbol}"
                ] = float(
                    weights[index]
                )

        rows.append(
            row
        )

    return pd.DataFrame(rows)
