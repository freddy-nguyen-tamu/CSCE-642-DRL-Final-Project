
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
    cap_risky_weights,
    normalize_benchmark_residual_weights,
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
        self.downside_penalty = float(config.get("downside_penalty", 0.0))
        self.drawdown_penalty_mode = str(config.get("drawdown_penalty_mode", "level"))
        if self.drawdown_penalty_mode not in {"level", "increase"}:
            raise ValueError("drawdown_penalty_mode must be level or increase")
        if not np.isfinite(self.downside_penalty) or self.downside_penalty < 0:
            raise ValueError("downside_penalty must be finite and nonnegative")
        self.include_risk_state = config.get("include_risk_state", False)
        if not isinstance(self.include_risk_state, bool):
            raise ValueError("include_risk_state must be a boolean")

        self.action_softmax_temperature = float(
            config.get("action_softmax_temperature", 1.0)
        )
        if not np.isfinite(self.action_softmax_temperature) or self.action_softmax_temperature <= 0.0:
            raise ValueError("action_softmax_temperature must be positive")

        # A configurable market-core fraction anchors a portion of *invested*
        # capital in SPY. The actor still controls total equity exposure via
        # its cash action and controls the remaining risky allocation.
        self.benchmark_core_fraction = float(config.get("benchmark_core_fraction", 0.0))
        if (not np.isfinite(self.benchmark_core_fraction)
                or not 0.0 <= self.benchmark_core_fraction <= 1.0):
            raise ValueError("benchmark_core_fraction must be within [0, 1]")

        # v8 residual policy: learns whether active ETF exposure merits moving
        # away from SPY, rather than allocating to every ETF by default.
        self.benchmark_residual_enabled = config.get("benchmark_residual_enabled", False)
        if not isinstance(self.benchmark_residual_enabled, bool):
            raise ValueError("benchmark_residual_enabled must be boolean")
        self.benchmark_active_max_fraction = float(config.get("benchmark_active_max_fraction", 0.45))
        self.benchmark_active_advantage_threshold = float(config.get("benchmark_active_advantage_threshold", 1.5))
        self.benchmark_active_gate_sharpness = float(config.get("benchmark_active_gate_sharpness", 4.0))
        self.benchmark_max_weight = float(config.get("benchmark_max_weight", 1.0))
        self.benchmark_residual_cash_scale = config.get("benchmark_residual_cash_scale", None)
        if self.benchmark_residual_cash_scale is not None:
            if isinstance(self.benchmark_residual_cash_scale, bool):
                raise ValueError("benchmark_residual_cash_scale must be numeric")
            self.benchmark_residual_cash_scale = float(self.benchmark_residual_cash_scale)
            if (not np.isfinite(self.benchmark_residual_cash_scale)
                    or self.benchmark_residual_cash_scale <= 0.0):
                raise ValueError("benchmark_residual_cash_scale must be positive")
        if isinstance(config.get("benchmark_residual_cash_bias"), bool):
            raise ValueError("benchmark_residual_cash_bias must be numeric")
        self.benchmark_residual_cash_bias = float(config.get("benchmark_residual_cash_bias", -4.0))
        if not np.isfinite(self.benchmark_residual_cash_bias):
            raise ValueError("benchmark_residual_cash_bias must be finite")
        # v13: a low-drag cash baseline whose defensive bias can increase with
        # *already observed* realized SPY volatility. Policy cash action remains
        # free to raise or lower cash; this is not a future-return prediction.
        self.cash_risk_enabled = config.get("cash_risk_enabled", False)
        if not isinstance(self.cash_risk_enabled, bool):
            raise ValueError("cash_risk_enabled must be boolean")
        for option, default, positive in (
            ("cash_risk_vol_threshold", 0.025, False),
            ("cash_risk_vol_sensitivity", 120.0, True),
            ("cash_risk_max_logit_bump", 3.0, True),
        ):
            value = config.get(option, default)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not np.isfinite(value) or value < 0.0
                    or (positive and value <= 0.0)):
                raise ValueError(f"{option} must be a finite {'positive' if positive else 'nonnegative'} number")
            setattr(self, option, float(value))
        if not np.isfinite(self.benchmark_active_max_fraction) or not 0 <= self.benchmark_active_max_fraction <= 1:
            raise ValueError("benchmark_active_max_fraction must be within [0, 1]")
        if not np.isfinite(self.benchmark_active_advantage_threshold) or self.benchmark_active_advantage_threshold < 0:
            raise ValueError("benchmark_active_advantage_threshold must be finite and nonnegative")
        if not np.isfinite(self.benchmark_active_gate_sharpness) or self.benchmark_active_gate_sharpness <= 0:
            raise ValueError("benchmark_active_gate_sharpness must be positive")
        if not np.isfinite(self.benchmark_max_weight) or not 0 < self.benchmark_max_weight <= 1:
            raise ValueError("benchmark_max_weight must be within (0, 1]")
        if self.benchmark_residual_enabled and self.benchmark_core_fraction:
            raise ValueError("Do not combine residual policy with fixed benchmark core")

        self.benchmark_outperformance_bonus = config.get(
            "benchmark_outperformance_bonus", 0.0
        )
        self.benchmark_outperformance_cap = config.get(
            "benchmark_outperformance_cap", 0.01
        )
        for name in ("benchmark_outperformance_bonus", "benchmark_outperformance_cap"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not np.isfinite(value)):
                raise ValueError(f"{name} must be a finite numeric value")
            setattr(self, name, float(value))
        if self.benchmark_outperformance_bonus < 0.0:
            raise ValueError("benchmark_outperformance_bonus must be nonnegative")
        if not 0.0 < self.benchmark_outperformance_cap <= 0.20:
            raise ValueError("benchmark_outperformance_cap must be in (0, 0.20]")
        self.benchmark_shortfall_penalty = float(
            config.get("benchmark_shortfall_penalty", 0.0)
        )
        if (not np.isfinite(self.benchmark_shortfall_penalty)
                or self.benchmark_shortfall_penalty < 0.0):
            raise ValueError("benchmark_shortfall_penalty must be finite and nonnegative")

        self.max_weight = float(config.get("max_weight", 1.0))
        if not np.isfinite(self.max_weight) or not 0.0 < self.max_weight <= 1.0:
            raise ValueError("max_weight must be within (0, 1]")

        self.min_trade_weight = float(config.get("min_trade_weight", 0.0))
        if not np.isfinite(self.min_trade_weight) or not 0.0 <= self.min_trade_weight <= 1.0:
            raise ValueError("min_trade_weight must be within [0, 1]")

        cadence = config.get("rebalance_frequency", "daily")
        cadence_steps = {"daily": 1, "weekly": 5, "monthly": 21}
        if isinstance(cadence, str):
            if cadence not in cadence_steps:
                raise ValueError("rebalance_frequency must be daily, weekly, monthly, or a positive bar count")
            self.rebalance_every_bars = cadence_steps[cadence]
        elif isinstance(cadence, int) and not isinstance(cadence, bool) and cadence > 0:
            self.rebalance_every_bars = cadence
        else:
            raise ValueError("rebalance_frequency must be daily, weekly, monthly, or a positive bar count")
        # Training-only random contiguous windows prevent the policy from
        # memorizing one fixed 2016-2022 trajectory. Validation/test environments
        # retain the original full-history, deterministic protocol.
        window = config.get("training_episode_bars", 0)
        if isinstance(window, bool) or not isinstance(window, int) or window < 0:
            raise ValueError("training_episode_bars must be a nonnegative integer")
        if window == 1:
            raise ValueError("training_episode_bars must be zero or at least two")
        self.training_episode_bars = window
        self._episode_start_index = 0
        self._episode_end_index = len(self.timestamps) - 1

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
            + (2 if self.include_risk_state else 0)
            + 3  # next-order readiness, cash ratio, drawdown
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

        # Keep cash and drawdown in the last two slots for compatibility.
        # The first slot gives the agent the rebalance phase: otherwise a
        # weekly policy cannot tell when its action will actually be executed.
        portfolio_state_low = np.zeros(3, dtype=np.float32)
        portfolio_state_high = np.ones(3, dtype=np.float32)

        observation_low = np.concatenate(
            [
                feature_low,
                weight_low,
                np.zeros(2 if self.include_risk_state else 0, dtype=np.float32),
                portfolio_state_low,
            ]
        )

        observation_high = np.concatenate(
            [
                feature_high,
                weight_high,
                np.ones(2 if self.include_risk_state else 0, dtype=np.float32),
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
        self._recent_portfolio_log_returns: list[float] = []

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

    def _observed_market_volatility(self) -> float:
        """Realized SPY volatility using closes up to the decision bar only."""
        recent = self._close[max(0, self._index - 20):self._index + 1,
                             self._benchmark_index]
        if len(recent) < 3:
            return 0.0
        return float(np.std(np.diff(np.log(recent))))

    def _cash_risk_logit_bump(self) -> float:
        """Bounded high-volatility offset; actor cash signal still controls exposure."""
        if not self.cash_risk_enabled:
            return 0.0
        excess_vol = max(0.0, self._observed_market_volatility()
                         - self.cash_risk_vol_threshold)
        return min(self.cash_risk_max_logit_bump,
                   self.cash_risk_vol_sensitivity * excess_vol)

    def _risk_state(self) -> np.ndarray:
        # Both features use only observations available at the current close.
        market_vol = self._observed_market_volatility()
        portfolio_losses = np.minimum(
            np.array(self._recent_portfolio_log_returns[-20:], dtype=float), 0.0
        )
        downside = float(np.sqrt(np.mean(portfolio_losses ** 2))) if len(portfolio_losses) else 0.0
        return np.clip([market_vol / 0.06, downside / 0.06], 0, 1).astype(np.float32)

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
                self._risk_state() if self.include_risk_state else np.empty(0),
                np.array(
                    [
                        1.0 - ((self._index - self._episode_start_index)
                               % self.rebalance_every_bars)
                        / self.rebalance_every_bars,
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

        # Draw training episodes from different historical regimes. All
        # features remain causal and the held-out data is never consulted.
        last = len(self.timestamps) - 1
        if self.training_episode_bars and self.training_episode_bars < last:
            latest_start = last - self.training_episode_bars
            self._episode_start_index = int(
                self.np_random.integers(0, latest_start + 1)
            )
            self._episode_end_index = (
                self._episode_start_index + self.training_episode_bars
            )
        else:
            self._episode_start_index = 0
            self._episode_end_index = last

        self._index = self._episode_start_index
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
        self._recent_portfolio_log_returns = []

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

        cash_risk_logit_bump = self._cash_risk_logit_bump()
        if self.benchmark_residual_enabled:
            raw_target_weights = normalize_benchmark_residual_weights(
                action_values,
                benchmark_index=self._benchmark_index,
                temperature=self.action_softmax_temperature,
                active_max_fraction=self.benchmark_active_max_fraction,
                advantage_threshold=self.benchmark_active_advantage_threshold,
                gate_sharpness=self.benchmark_active_gate_sharpness,
                cash_action_scale=self.benchmark_residual_cash_scale,
                cash_action_bias=self.benchmark_residual_cash_bias + cash_risk_logit_bump,
            )
            # A diversified SPY position has a separate limit from individual
            # ETFs. Any SPY overflow becomes cash, not an unwanted active bet.
            spy_overflow = max(0.0, raw_target_weights[self._benchmark_index] - self.benchmark_max_weight)
            raw_target_weights[self._benchmark_index] -= spy_overflow
            raw_target_weights[-1] += spy_overflow
            per_asset_caps = np.full(self.asset_count, self.max_weight, dtype=float)
            per_asset_caps[self._benchmark_index] = self.benchmark_max_weight
            full_target_weights = cap_risky_weights(
                raw_target_weights, self.max_weight, per_asset_caps=per_asset_caps
            )
        else:
            raw_target_weights = normalize_long_only_weights(
                action_values, temperature=self.action_softmax_temperature
            )
            if self.benchmark_core_fraction:
                # Legacy v4 benchmark core is unchanged when explicitly enabled.
                invested = float(raw_target_weights[:-1].sum())
                core = self.benchmark_core_fraction * invested
                raw_target_weights[:-1] *= (1.0 - self.benchmark_core_fraction)
                raw_target_weights[self._benchmark_index] += core
            full_target_weights = cap_risky_weights(
                raw_target_weights, self.max_weight
            )
        target_weights = full_target_weights[:-1]
        target_cash_weight = float(full_target_weights[-1])

        next_index = self._index + 1
        raw_execution_prices = self._open[next_index]
        raw_pretrade_value = calculate_portfolio_value(
            self.cash,
            self.holdings,
            raw_execution_prices,
        )

        # Decisions are evaluated every bar, but orders are sent only on the
        # configured rebalance bars and when target drift merits the cost.
        current_allocation = np.r_[
            self.holdings * raw_execution_prices / raw_pretrade_value,
            self.cash / raw_pretrade_value,
        ]
        schedule_due = (
            (next_index - self._episode_start_index - 1)
            % self.rebalance_every_bars == 0
        )
        drift = float(np.max(np.abs(full_target_weights - current_allocation)))
        rebalance_executed = bool(schedule_due and drift > self.min_trade_weight)

        transaction_cost = 0.0
        slippage_cost = 0.0
        turnover = 0.0
        target_holdings = self.holdings.copy()
        cash_after = float(self.cash)

        if rebalance_executed:
            # Value inventory at the actual unmodified market OPEN. Slippage
            # applies ONLY to the delta traded, never to inventory already held.
            # Solve for position sizes net of commissions + execution friction.
            estimated_friction = 0.0
            for _ in range(40):
                investable = max(raw_pretrade_value - estimated_friction, 0.0)
                target_holdings = investable * target_weights / raw_execution_prices
                trade_values = (target_holdings - self.holdings) * raw_execution_prices
                cost = calculate_transaction_cost(
                    trade_values, self.transaction_cost_rate
                )
                slip = float(np.abs(trade_values).sum() * self.slippage_rate)
                friction = cost + slip
                if abs(friction - estimated_friction) < 1e-9:
                    break
                estimated_friction = friction

            share_changes = target_holdings - self.holdings
            trade_values = share_changes * raw_execution_prices
            transaction_cost = calculate_transaction_cost(
                trade_values, self.transaction_cost_rate
            )
            execution_prices = apply_slippage(
                raw_execution_prices, np.sign(share_changes), self.slippage_rate
            )
            slippage_cost = float(np.abs(trade_values).sum() * self.slippage_rate)
            cash_after = float(
                self.cash - np.dot(share_changes, execution_prices) - transaction_cost
            )
            turnover = float(np.abs(trade_values).sum() / raw_pretrade_value)

            if cash_after < 0.0 and abs(cash_after) < 1e-7:
                cash_after = 0.0
            if cash_after < 0.0:
                raise RuntimeError("Execution produced negative cash")

        self.cash = float(cash_after)
        self.holdings = target_holdings
        self._index = next_index

        current_value = self._portfolio_value_at_close()

        previous_drawdown = self.drawdown
        self._recent_portfolio_log_returns.append(float(np.log(current_value / previous_value)))
        if len(self._recent_portfolio_log_returns) > 20:
            self._recent_portfolio_log_returns.pop(0)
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

        # The market's close-to-close return is only used after the next bar
        # closes. It is never supplied as a feature before the decision.
        benchmark_log_return = float(np.log(
            self._close[self._index, self._benchmark_index]
            / self._close[self._index - 1, self._benchmark_index]
        ))

        reward = calculate_reward(
            previous_value=previous_value,
            current_value=current_value,
            turnover=turnover,
            drawdown=self.drawdown,
            turnover_penalty=self.turnover_penalty,
            drawdown_penalty=self.drawdown_penalty,
            drawdown_increase=(
                max(0.0, self.drawdown - previous_drawdown)
                if self.drawdown_penalty_mode == "increase" else None
            ),
            downside_penalty=self.downside_penalty,
            benchmark_log_return=benchmark_log_return,
            benchmark_shortfall_penalty=self.benchmark_shortfall_penalty,
            benchmark_outperformance_bonus=self.benchmark_outperformance_bonus,
            benchmark_outperformance_cap=self.benchmark_outperformance_cap,
        )

        self._terminated = self._index >= self._episode_end_index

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
            "slippage_cost": slippage_cost,
            "rebalance_executed": rebalance_executed,
            "benchmark_core_fraction": self.benchmark_core_fraction,
            "benchmark_residual_enabled": self.benchmark_residual_enabled,
            "cash_risk_logit_bump": cash_risk_logit_bump,
            "observed_market_volatility": self._observed_market_volatility(),
            "active_risky_fraction": float(
                (full_target_weights[:-1].sum() - full_target_weights[self._benchmark_index])
                / max(full_target_weights[:-1].sum(), 1e-12)
            ),
            "benchmark_log_return": benchmark_log_return,
            "active_log_return": float(np.log(current_value / previous_value)) - benchmark_log_return,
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
