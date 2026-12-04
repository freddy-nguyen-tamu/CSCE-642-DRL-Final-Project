from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from rl_trading.environments.accounting import (
    calculate_portfolio_value,
)
from rl_trading.environments.constraints import (
    normalize_long_only_weights,
)
from rl_trading.environments.execution import (
    rebalance_portfolio,
)
from rl_trading.environments.reward import (
    calculate_reward,
)
from rl_trading.environments.slippage import (
    apply_slippage,
)
from rl_trading.environments.transaction_costs import (
    calculate_transaction_cost,
)


class PortfolioEnv(gym.Env):
    metadata = {
        "render_modes": [],
    }

    def __init__(
        self,
        data: pd.DataFrame,
        config: dict[str, Any],
    ) -> None:
        super().__init__()

        required = {
            "timestamp",
            "symbol",
            "open",
            "close",
        }

        missing = sorted(
            required.difference(data.columns)
        )

        if missing:
            raise ValueError(
                f"Missing environment columns: {missing}"
            )

        working = data.copy()

        working["timestamp"] = pd.to_datetime(
            working["timestamp"],
            errors="coerce",
        )

        if working["timestamp"].isna().any():
            raise ValueError(
                "Environment data has invalid timestamps"
            )

        if working.duplicated(
            subset=["timestamp", "symbol"]
        ).any():
            raise ValueError(
                "Environment data contains duplicate rows"
            )

        self.symbols = sorted(
            working["symbol"].astype(str).unique()
        )

        self.timestamps = sorted(
            working["timestamp"].unique()
        )

        if len(self.symbols) == 0:
            raise ValueError(
                "Environment needs at least one symbol"
            )

        if len(self.timestamps) < 2:
            raise ValueError(
                "Environment needs at least two timestamps"
            )

        expected_symbols = set(self.symbols)

        for _, group in working.groupby("timestamp"):
            if set(group["symbol"].astype(str)) != expected_symbols:
                raise ValueError(
                    "Every timestamp must contain every symbol"
                )

        self.feature_columns = list(
            config.get(
                "feature_columns",
                ["close"],
            )
        )

        if not self.feature_columns:
            raise ValueError(
                "feature_columns must not be empty"
            )

        missing_features = [
            column
            for column in self.feature_columns
            if column not in working.columns
        ]

        if missing_features:
            raise ValueError(
                f"Missing feature columns: {missing_features}"
            )

        working = working.sort_values(
            ["timestamp", "symbol"],
            kind="stable",
        ).reset_index(drop=True)

        self.data = working
        self.config = dict(config)

        self.initial_cash = float(
            config.get(
                "initial_cash",
                100000.0,
            )
        )

        self.transaction_cost_rate = float(
            config.get(
                "transaction_cost_rate",
                0.0,
            )
        )

        self.slippage_rate = float(
            config.get(
                "slippage_rate",
                0.0,
            )
        )

        self.turnover_penalty = float(
            config.get(
                "turnover_penalty",
                0.0,
            )
        )

        self.drawdown_penalty = float(
            config.get(
                "drawdown_penalty",
                0.0,
            )
        )

        self.action_softmax_temperature = float(
            config.get("action_softmax_temperature", 1.0)
        )
        if self.action_softmax_temperature <= 0.0:
            raise ValueError("action_softmax_temperature must be positive")
        self.benchmark_symbol = str(config.get("benchmark_symbol", "SPY"))
        if self.benchmark_symbol not in self.symbols:
            raise ValueError(f"Unknown benchmark symbol: {self.benchmark_symbol}")
        self._benchmark_index = self.symbols.index(self.benchmark_symbol)

        if self.initial_cash <= 0.0:
            raise ValueError(
                "initial_cash must be positive"
            )

        if self.transaction_cost_rate < 0.0:
            raise ValueError(
                "transaction_cost_rate must be nonnegative"
            )

        if self.slippage_rate < 0.0:
            raise ValueError(
                "slippage_rate must be nonnegative"
            )

        self._open = self._pivot("open")
        self._close = self._pivot("close")

        feature_parts = [
            self._pivot(column)
            for column in self.feature_columns
        ]

        self._features = np.concatenate(
            feature_parts,
            axis=1,
        ).astype(
            np.float32,
            copy=False,
        )

        if not np.isfinite(self._features).all():
            raise ValueError(
                "Environment features must be finite"
            )

        self.asset_count = len(self.symbols)

        observation_size = (
            self._features.shape[1]
            + self.asset_count
            + 2
        )

        float_limit = np.finfo(
            np.float32
        ).max

        feature_count = self._features.shape[1]

        feature_low = np.full(
            feature_count,
            -float_limit,
            dtype=np.float32,
        )

        feature_high = np.full(
            feature_count,
            float_limit,
            dtype=np.float32,
        )

        weight_low = np.zeros(
            self.asset_count,
            dtype=np.float32,
        )

        weight_high = np.ones(
            self.asset_count,
            dtype=np.float32,
        )

        portfolio_state_low = np.array(
            [
                0.0,
                0.0,
            ],
            dtype=np.float32,
        )

        portfolio_state_high = np.array(
            [
                1.0,
                1.0,
            ],
            dtype=np.float32,
        )

        observation_low = np.concatenate(
            [
                feature_low,
                weight_low,
                portfolio_state_low,
            ]
        )

        observation_high = np.concatenate(
            [
                feature_high,
                weight_high,
                portfolio_state_high,
            ]
        )

        if observation_low.shape != (
            observation_size,
        ):
            raise RuntimeError(
                "Observation lower bounds have invalid shape"
            )

        if observation_high.shape != (
            observation_size,
        ):
            raise RuntimeError(
                "Observation upper bounds have invalid shape"
            )

        self.observation_space = spaces.Box(
            low=observation_low,
            high=observation_high,
            dtype=np.float32,
        )

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.asset_count + 1,),
            dtype=np.float32,
        )

        self._index = 0
        self.cash = self.initial_cash
        self.holdings = np.zeros(
            self.asset_count,
            dtype=float,
        )
        self.current_weights = np.zeros(
            self.asset_count,
            dtype=float,
        )
        self.peak_value = self.initial_cash
        self.drawdown = 0.0
        self._terminated = False

    def _pivot(
        self,
        column: str,
    ) -> np.ndarray:
        frame = self.data.pivot(
            index="timestamp",
            columns="symbol",
            values=column,
        )

        frame = frame.reindex(
            index=self.timestamps,
            columns=self.symbols,
        )

        values = frame.to_numpy(
            dtype=float,
        )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Environment column {column} contains missing values"
            )

        return values

    def _portfolio_value_at_close(self) -> float:
        return calculate_portfolio_value(
            self.cash,
            self.holdings,
            self._close[self._index],
        )

    def _build_observation(self) -> np.ndarray:
        portfolio_value = self._portfolio_value_at_close()

        cash_ratio = (
            self.cash / portfolio_value
            if portfolio_value > 0.0
            else 0.0
        )

        observation = np.concatenate(
            [
                self._features[self._index],
                self.current_weights,
                np.array(
                    [
                        cash_ratio,
                        self.drawdown,
                    ],
                    dtype=float,
                ),
            ]
        )

        return observation.astype(
            np.float32,
            copy=False,
        )

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(
            seed=seed,
        )

        self._index = 0
        self.cash = self.initial_cash
        self.holdings = np.zeros(
            self.asset_count,
            dtype=float,
        )
        self.current_weights = np.zeros(
            self.asset_count,
            dtype=float,
        )
        self.peak_value = self.initial_cash
        self.drawdown = 0.0
        self._terminated = False

        observation = self._build_observation()

        info = {
            "timestamp": self.timestamps[self._index],
            "portfolio_value": self.initial_cash,
        }

        return observation, info

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[
        np.ndarray,
        float,
        bool,
        bool,
        dict[str, Any],
    ]:
        if self._terminated:
            raise RuntimeError(
                "Episode has already terminated"
            )

        action_values = np.asarray(
            action,
            dtype=float,
        )

        if action_values.shape != (self.asset_count + 1,):
            raise ValueError(
                "Action shape does not match asset count plus cash"
            )

        if not np.isfinite(action_values).all():
            raise ValueError(
                "Action must contain finite values"
            )

        previous_value = self._portfolio_value_at_close()

        full_target_weights = normalize_long_only_weights(
            action_values,
            temperature=self.action_softmax_temperature,
        )
        target_weights = full_target_weights[:-1]
        target_cash_weight = float(full_target_weights[-1])

        next_index = self._index + 1

        raw_execution_prices = self._open[
            next_index
        ]

        raw_pretrade_value = calculate_portfolio_value(
            self.cash,
            self.holdings,
            raw_execution_prices,
        )

        preliminary_holdings = (
            raw_pretrade_value * target_weights
            / raw_execution_prices
        )

        directions = np.sign(
            preliminary_holdings - self.holdings
        )

        execution_prices = apply_slippage(
            raw_execution_prices,
            directions,
            self.slippage_rate,
        )

        pretrade_value = calculate_portfolio_value(
            self.cash,
            self.holdings,
            execution_prices,
        )

        transaction_cost = 0.0
        target_holdings = self.holdings.copy()

        for _ in range(10):
            investable_value = max(
                pretrade_value - transaction_cost,
                0.0,
            )

            target_holdings = (
                investable_value * target_weights
                / execution_prices
            )

            trade_values = (
                target_holdings - self.holdings
            ) * execution_prices

            new_cost = calculate_transaction_cost(
                trade_values,
                self.transaction_cost_rate,
            )

            if np.isclose(
                new_cost,
                transaction_cost,
                rtol=0.0,
                atol=1e-10,
            ):
                transaction_cost = new_cost
                break

            transaction_cost = new_cost

        trade_values = (
            target_holdings - self.holdings
        ) * execution_prices

        turnover = (
            float(np.abs(trade_values).sum())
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

        cash_after = (
            pretrade_value
            - transaction_cost
            - position_value
        )
        # cash_after naturally includes the intentional cash target plus
        # any tiny execution residual after transaction costs.

        if cash_after < 0.0 and abs(cash_after) < 1e-7:
            cash_after = 0.0

        if cash_after < 0.0:
            raise RuntimeError(
                "Execution produced negative cash"
            )

        self.cash = float(cash_after)
        self.holdings = target_holdings
        self._index = next_index

        current_value = self._portfolio_value_at_close()

        self.peak_value = max(
            self.peak_value,
            current_value,
        )

        self.drawdown = (
            (self.peak_value - current_value)
            / self.peak_value
            if self.peak_value > 0.0
            else 0.0
        )

        position_values = (
            self.holdings
            * self._close[self._index]
        )

        if current_value > 0.0:
            self.current_weights = (
                position_values / current_value
            )
        else:
            self.current_weights = np.zeros(
                self.asset_count,
                dtype=float,
            )

        reward = calculate_reward(
            previous_value=previous_value,
            current_value=current_value,
            turnover=turnover,
            drawdown=self.drawdown,
            turnover_penalty=self.turnover_penalty,
            drawdown_penalty=self.drawdown_penalty,
        )

        self._terminated = (
            self._index
            == len(self.timestamps) - 1
        )

        observation = self._build_observation()

        info = {
            "timestamp": self.timestamps[self._index],
            "portfolio_value": current_value,
            "weights": self.current_weights.copy(),
            "target_weights": target_weights.copy(),
            "target_cash_weight": target_cash_weight,
            "full_target_weights": full_target_weights.copy(),
            "turnover": turnover,
            "transaction_cost": transaction_cost,
            "drawdown": self.drawdown,
            "cash": self.cash,
            "benchmark_return": float(
                self._close[self._index, self._benchmark_index]
                / self._close[self._index - 1, self._benchmark_index]
                - 1.0
            ),
        }

        return (
            observation,
            float(reward),
            self._terminated,
            False,
            info,
        )
