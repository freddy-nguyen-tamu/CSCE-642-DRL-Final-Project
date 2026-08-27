from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from rl_trading.environments.accounting import calculate_portfolio_value
from rl_trading.environments.execution import rebalance_portfolio
from rl_trading.environments.slippage import apply_slippage
from rl_trading.environments.transaction_costs import calculate_transaction_cost


WeightFunction = Callable[[pd.DataFrame], np.ndarray]


def prepare_market_panel(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[pd.Timestamp]]:
    """Build aligned open and close panels and preserve chronology."""
    required = {
        "timestamp",
        "symbol",
        "open",
        "close",
    }

    missing = sorted(required.difference(data.columns))

    if missing:
        raise ValueError(
            f"Missing baseline columns: {missing}"
        )

    working = data.copy()

    working["timestamp"] = pd.to_datetime(
        working["timestamp"],
        errors="coerce",
    )

    if working["timestamp"].isna().any():
        raise ValueError(
            "Baseline data contains invalid timestamps"
        )

    if working.duplicated(
        subset=["timestamp", "symbol"]
    ).any():
        raise ValueError(
            "Baseline data contains duplicate rows"
        )

    symbols = sorted(
        working["symbol"].astype(str).unique()
    )

    timestamps = sorted(
        working["timestamp"].unique()
    )

    if not symbols:
        raise ValueError(
            "Baseline data needs at least one symbol"
        )

    if len(timestamps) < 2:
        raise ValueError(
            "Baseline data needs at least two timestamps"
        )

    expected_symbols = set(symbols)

    for _, group in working.groupby("timestamp"):
        if set(group["symbol"].astype(str)) != expected_symbols:
            raise ValueError(
                "Every timestamp must contain every symbol"
            )

    opens = (
        working.pivot(
            index="timestamp",
            columns="symbol",
            values="open",
        )
        .reindex(
            index=timestamps,
            columns=symbols,
        )
        .astype(float)
    )

    closes = (
        working.pivot(
            index="timestamp",
            columns="symbol",
            values="close",
        )
        .reindex(
            index=timestamps,
            columns=symbols,
        )
        .astype(float)
    )

    if not np.isfinite(opens.to_numpy()).all():
        raise ValueError(
            "Baseline open prices must be finite"
        )

    if not np.isfinite(closes.to_numpy()).all():
        raise ValueError(
            "Baseline close prices must be finite"
        )

    if (opens.to_numpy() <= 0.0).any():
        raise ValueError(
            "Baseline open prices must be positive"
        )

    if (closes.to_numpy() <= 0.0).any():
        raise ValueError(
            "Baseline close prices must be positive"
        )

    return opens, closes, symbols, timestamps


def simulate_weight_strategy(
    data: pd.DataFrame,
    weight_function: WeightFunction,
    strategy_name: str,
    *,
    initial_cash: float = 100000.0,
    transaction_cost_rate: float = 0.0,
    slippage_rate: float = 0.0,
    benchmark_symbol: str = "SPY",
) -> pd.DataFrame:
    """Simulate causal next open execution and return standard history."""
    if initial_cash <= 0.0:
        raise ValueError(
            "initial_cash must be positive"
        )

    if transaction_cost_rate < 0.0:
        raise ValueError(
            "transaction_cost_rate must be nonnegative"
        )

    if slippage_rate < 0.0:
        raise ValueError(
            "slippage_rate must be nonnegative"
        )

    opens, closes, symbols, timestamps = prepare_market_panel(
        data
    )

    if benchmark_symbol not in symbols:
        benchmark_symbol = symbols[0]

    benchmark_index = symbols.index(
        benchmark_symbol
    )

    asset_count = len(symbols)

    cash = float(initial_cash)
    holdings = np.zeros(
        asset_count,
        dtype=float,
    )
    peak_value = float(initial_cash)

    rows = [
        {
            "timestamp": timestamps[0],
            "portfolio_value": float(initial_cash),
            "cash": float(initial_cash),
            "turnover": 0.0,
            "transaction_cost": 0.0,
            "drawdown": 0.0,
            "strategy_name": strategy_name,
            "benchmark_return": np.nan,
            **{
                f"weight_{symbol}": 0.0
                for symbol in symbols
            },
        }
    ]

    for index in range(
        len(timestamps) - 1
    ):
        close_history = closes.iloc[
            : index + 1
        ]

        target_weights = np.asarray(
            weight_function(close_history),
            dtype=float,
        )

        if target_weights.shape != (
            asset_count,
        ):
            raise ValueError(
                "Baseline weight function returned invalid shape"
            )

        if not np.isfinite(
            target_weights
        ).all():
            raise ValueError(
                "Baseline weights must be finite"
            )

        if (
            target_weights < 0.0
        ).any():
            raise ValueError(
                "Baseline weights must be nonnegative"
            )

        if not np.isclose(
            target_weights.sum(),
            1.0,
            atol=1e-8,
        ):
            raise ValueError(
                "Baseline weights must sum to one"
            )

        next_open = opens.iloc[
            index + 1
        ].to_numpy(
            dtype=float
        )

        raw_pretrade_value = (
            calculate_portfolio_value(
                cash,
                holdings,
                next_open,
            )
        )

        preliminary_holdings = (
            rebalance_portfolio(
                raw_pretrade_value,
                holdings,
                next_open,
                target_weights,
            )
        )

        directions = np.sign(
            preliminary_holdings - holdings
        )

        execution_prices = apply_slippage(
            next_open,
            directions,
            slippage_rate,
        )

        pretrade_value = (
            calculate_portfolio_value(
                cash,
                holdings,
                execution_prices,
            )
        )

        transaction_cost = 0.0
        target_holdings = (
            holdings.copy()
        )

        for _ in range(10):
            investable_value = max(
                pretrade_value
                - transaction_cost,
                0.0,
            )

            target_holdings = (
                rebalance_portfolio(
                    investable_value,
                    holdings,
                    execution_prices,
                    target_weights,
                )
            )

            trade_values = (
                target_holdings
                - holdings
            ) * execution_prices

            new_cost = (
                calculate_transaction_cost(
                    trade_values,
                    transaction_cost_rate,
                )
            )

            if np.isclose(
                new_cost,
                transaction_cost,
                rtol=0.0,
                atol=1e-10,
            ):
                transaction_cost = (
                    new_cost
                )
                break

            transaction_cost = new_cost

        trade_values = (
            target_holdings - holdings
        ) * execution_prices

        turnover = (
            float(
                np.abs(
                    trade_values
                ).sum()
            )
            / pretrade_value
            if pretrade_value > 0.0
            else 0.0
        )

        position_value = float(
            np.dot(
                target_holdings,
                execution_prices,
            )
        )

        cash = float(
            pretrade_value
            - transaction_cost
            - position_value
        )

        if (
            cash < 0.0
            and abs(cash) < 1e-7
        ):
            cash = 0.0

        if cash < 0.0:
            raise RuntimeError(
                "Baseline execution produced negative cash"
            )

        holdings = target_holdings

        next_close = closes.iloc[
            index + 1
        ].to_numpy(
            dtype=float
        )

        current_value = (
            calculate_portfolio_value(
                cash,
                holdings,
                next_close,
            )
        )

        peak_value = max(
            peak_value,
            current_value,
        )

        drawdown = (
            (peak_value - current_value)
            / peak_value
            if peak_value > 0.0
            else 0.0
        )

        position_values = (
            holdings * next_close
        )

        current_weights = (
            position_values
            / current_value
            if current_value > 0.0
            else np.zeros(
                asset_count,
                dtype=float,
            )
        )

        benchmark_return = (
            closes.iloc[
                index + 1,
                benchmark_index,
            ]
            / closes.iloc[
                index,
                benchmark_index,
            ]
            - 1.0
        )

        rows.append(
            {
                "timestamp": timestamps[
                    index + 1
                ],
                "portfolio_value": float(
                    current_value
                ),
                "cash": cash,
                "turnover": turnover,
                "transaction_cost": float(
                    transaction_cost
                ),
                "drawdown": float(
                    drawdown
                ),
                "strategy_name": (
                    strategy_name
                ),
                "benchmark_return": float(
                    benchmark_return
                ),
                **{
                    f"weight_{symbol}": float(
                        current_weights[
                            symbol_index
                        ]
                    )
                    for symbol_index, symbol
                    in enumerate(symbols)
                },
            }
        )

    return pd.DataFrame(rows)
