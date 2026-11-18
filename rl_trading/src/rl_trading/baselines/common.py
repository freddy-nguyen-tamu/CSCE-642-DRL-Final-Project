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


def _execute_baseline_trade(
    cash: float,
    holdings: np.ndarray,
    next_open: np.ndarray,
    target_weights: np.ndarray,
    transaction_cost_rate: float,
    slippage_rate: float,
) -> tuple[float, np.ndarray, float, float]:
    asset_count = len(holdings)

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

    return cash, target_holdings, turnover, transaction_cost


def simulate_weight_strategy(
    data: pd.DataFrame,
    weight_function: WeightFunction,
    strategy_name: str,
    *,
    initial_cash: float = 100000.0,
    transaction_cost_rate: float = 0.0,
    slippage_rate: float = 0.0,
    benchmark_symbol: str = "SPY",
    warmup_closes: pd.DataFrame | None = None,
    rebalance_each_session: bool = True,
) -> pd.DataFrame:
    """Trade from the first panel row and use earlier closes only for signals."""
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

    if warmup_closes is not None:
        if list(warmup_closes.columns) != symbols:
            raise ValueError("Warm-up columns must match the sorted panel symbols")
        dates = warmup_closes.index
        if (
            not isinstance(dates, pd.DatetimeIndex)
            or dates.hasnans
            or not dates.is_unique
            or not dates.is_monotonic_increasing
            or dates.tz != closes.index.tz
            or (not dates.empty and dates[-1] >= timestamps[0])
        ):
            raise ValueError("Warm-up dates must be ordered and precede the scoring anchor")
        warmup_closes = warmup_closes.astype(float)
        values = warmup_closes.to_numpy()
        if not np.isfinite(values).all() or (values <= 0.0).any():
            raise ValueError("Warm-up close prices must be finite and positive")
        signal_closes = pd.concat([warmup_closes, closes])
        warmup_count = len(warmup_closes)
    else:
        signal_closes = closes
        warmup_count = 0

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
        turnover = transaction_cost = 0.0
        if index == 0 or rebalance_each_session:
            target_weights = np.asarray(
                weight_function(signal_closes.iloc[: warmup_count + index + 1]),
                dtype=float,
            )
            cash, holdings, turnover, transaction_cost = _execute_baseline_trade(
                cash,
                holdings,
                opens.iloc[index + 1].to_numpy(dtype=float),
                target_weights,
                transaction_cost_rate,
                slippage_rate,
            )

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
