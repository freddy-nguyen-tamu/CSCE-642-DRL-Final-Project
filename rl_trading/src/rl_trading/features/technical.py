from __future__ import annotations

import numpy as np
import pandas as pd


def add_technical_features(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """Add causal technical indicators derived only from trailing data."""
    required = {
        "timestamp",
        "symbol",
        "high",
        "low",
        "close",
        "volume",
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(
            f"Missing technical columns: {missing}"
        )

    working = data.sort_values(
        ["symbol", "timestamp"],
        kind="stable",
    ).copy()

    pieces = []
    for _, group in working.groupby("symbol", sort=False):
        group = group.copy()
        close = pd.to_numeric(
            group["close"],
            errors="coerce",
        ).astype(float)
        high = pd.to_numeric(
            group["high"],
            errors="coerce",
        ).astype(float)
        low = pd.to_numeric(
            group["low"],
            errors="coerce",
        ).astype(float)
        volume = pd.to_numeric(
            group["volume"],
            errors="coerce",
        ).astype(float)

        delta = close.diff()
        average_gain = delta.clip(lower=0.0).rolling(
            14,
            min_periods=14,
        ).mean()
        average_loss = (-delta.clip(upper=0.0)).rolling(
            14,
            min_periods=14,
        ).mean()

        rsi = pd.Series(
            np.nan,
            index=group.index,
            dtype=float,
        )
        normal = average_loss > 0.0
        relative_strength = (
            average_gain[normal]
            / average_loss[normal]
        )
        rsi.loc[normal] = (
            100.0
            - 100.0 / (1.0 + relative_strength)
        ) / 100.0

        gain_only = (
            average_gain > 0.0
        ) & average_loss.eq(0.0)
        loss_only = (
            average_loss > 0.0
        ) & average_gain.eq(0.0)
        flat = average_gain.eq(0.0) & average_loss.eq(0.0)
        rsi.loc[gain_only] = 1.0
        rsi.loc[loss_only] = 0.0
        rsi.loc[flat] = 0.5
        group["rsi_14"] = rsi

        ema_12 = close.ewm(
            span=12,
            adjust=False,
            min_periods=12,
        ).mean()
        ema_26 = close.ewm(
            span=26,
            adjust=False,
            min_periods=26,
        ).mean()
        macd = ema_12 - ema_26
        signal = macd.ewm(
            span=9,
            adjust=False,
            min_periods=9,
        ).mean()
        group["macd_ratio"] = macd / close
        group["macd_signal_ratio"] = signal / close
        group["macd_hist_ratio"] = (
            macd - signal
        ) / close

        previous_close = close.shift(1)
        true_range = pd.concat(
            [
                (high - low).abs(),
                (high - previous_close).abs(),
                (low - previous_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        group["atr_14_ratio"] = (
            true_range.rolling(
                14,
                min_periods=14,
            ).mean()
            / close
        )

        volume_mean = volume.rolling(
            20,
            min_periods=20,
        ).mean()
        volume_std = volume.rolling(
            20,
            min_periods=20,
        ).std(ddof=1)
        volume_z = (
            volume - volume_mean
        ) / volume_std.where(volume_std > 0.0)
        enough_volume = volume_mean.notna()
        volume_z.loc[
            enough_volume & volume_std.eq(0.0)
        ] = 0.0
        group["volume_z_20"] = volume_z

        trailing_peak = close.rolling(
            60,
            min_periods=60,
        ).max()
        group["drawdown_60d"] = (
            close / trailing_peak - 1.0
        )

        pieces.append(group)

    return (
        pd.concat(
            pieces,
            ignore_index=True,
        )
        .sort_values(
            ["timestamp", "symbol"],
            kind="stable",
        )
        .reset_index(drop=True)
    )
