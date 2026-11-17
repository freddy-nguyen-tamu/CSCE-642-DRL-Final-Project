
from __future__ import annotations
import numpy as np

def normalize_long_only_weights(action: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    values=np.asarray(action,dtype=float)
    if values.ndim!=1: raise ValueError("Action must be one dimensional")
    if values.size==0: raise ValueError("Action must not be empty")
    if not np.isfinite(values).all(): raise ValueError("Action must contain finite values")
    if not np.isfinite(temperature) or temperature<=0: raise ValueError("temperature must be positive")
    shifted=(values-np.max(values))/temperature; exp=np.exp(shifted); return exp/exp.sum()


def cap_risky_weights(
    full_weights: np.ndarray,
    max_asset_weight: float,
    *,
    per_asset_caps: np.ndarray | None = None,
) -> np.ndarray:
    """Cap each asset, redistribute overflow to other assets, then to cash.

    The final entry is the cash allocation. Preserve total weight, prevent
    leverage, and retain the requested cash allocation when there is capacity.
    """
    weights = np.asarray(full_weights, dtype=float)
    if weights.ndim != 1 or weights.size < 2:
        raise ValueError("Weights must contain assets and a cash entry")
    if not np.isfinite(weights).all() or (weights < 0.0).any():
        raise ValueError("Weights must be finite and nonnegative")
    if not np.isclose(weights.sum(), 1.0, rtol=0.0, atol=1e-8):
        raise ValueError("Weights must sum to one")
    if not np.isfinite(max_asset_weight) or not 0.0 < max_asset_weight <= 1.0:
        raise ValueError("max_asset_weight must be within (0, 1]")

    # Allow a diversified index benchmark to have a separately specified cap,
    # without relaxing the concentration limits on individual sector ETFs.
    caps = np.full(len(weights) - 1, float(max_asset_weight), dtype=float)
    if per_asset_caps is not None:
        caps = np.asarray(per_asset_caps, dtype=float)
        if caps.shape != (len(weights) - 1,):
            raise ValueError("per_asset_caps must match the number of risky assets")
        if (not np.isfinite(caps).all() or (caps <= 0.0).any()
                or (caps > 1.0).any()):
            raise ValueError("per_asset_caps must be finite and within (0, 1]")

    assets = np.minimum(weights[:-1], caps)
    excess = float((weights[:-1] - assets).sum())
    # Iterative capped redistribution, respecting the proportions of still-
    # eligible assets. If every asset is capped, excess remains in cash.
    for _ in range(len(assets)):
        if excess <= 1e-12:
            break
        room = np.maximum(caps - assets, 0.0)
        available = room > 1e-12
        if not available.any():
            break
        base = np.where(available, weights[:-1], 0.0)
        if base.sum() <= 0.0:
            base = room
        increment = np.minimum(room, excess * base / base.sum())
        filled = float(increment.sum())
        assets += increment
        excess = max(0.0, excess - filled)
        if filled < 1e-12:
            break

    result = np.r_[assets, weights[-1] + excess]
    # Correct accumulated floating-point roundoff in cash, never in positions.
    result[-1] = 1.0 - float(assets.sum())
    return result


def normalize_benchmark_residual_weights(
    action: np.ndarray,
    *,
    benchmark_index: int,
    temperature: float = 1.0,
    active_max_fraction: float = 0.45,
    advantage_threshold: float = 1.5,
    gate_sharpness: float = 4.0,
    cash_action_scale: float | None = None,
    cash_action_bias: float = -4.0,
) -> np.ndarray:
    """Benchmark-relative active allocation, without future returns or lookahead.

    Optional separate cash sigmoid reduces universe-size-dependent cash drag.
    Leaving cash_action_scale=None preserves the v8 cash mapping exactly.
    The invested
    sleeve defaults to the diversified benchmark; the actor increases the
    active sleeve only by raising non-benchmark logits above the benchmark's
    logit. A bounded smooth gate avoids turnover on neutral/weak preferences.
    No external momentum rule or new neural-action dimension is introduced.
    """
    values = np.asarray(action, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("Action must contain at least one asset and cash")
    if not np.isfinite(values).all():
        raise ValueError("Action must contain finite values")
    asset_count = values.size - 1
    if isinstance(benchmark_index, bool) or not isinstance(benchmark_index, (int, np.integer)) or not 0 <= benchmark_index < asset_count:
        raise ValueError("benchmark_index must name a risky asset")
    for name, number, low, strict in (
        ("temperature", temperature, 0.0, True),
        ("active_max_fraction", active_max_fraction, 0.0, False),
        ("advantage_threshold", advantage_threshold, 0.0, False),
        ("gate_sharpness", gate_sharpness, 0.0, True),
    ):
        if isinstance(number, bool) or not np.isscalar(number) or not np.isfinite(number) or (number <= low if strict else number < low):
            raise ValueError(f"{name} is invalid")
    if active_max_fraction > 1.0:
        raise ValueError("active_max_fraction must not exceed one")

    if cash_action_scale is None:
        cash = float(normalize_long_only_weights(values, temperature)[-1])
    else:
        if (isinstance(cash_action_scale, bool)
                or not np.isfinite(cash_action_scale)
                or cash_action_scale <= 0.0):
            raise ValueError("cash_action_scale must be positive and finite")
        if (isinstance(cash_action_bias, bool)
                or not np.isfinite(cash_action_bias)):
            raise ValueError("cash_action_bias must be finite")
        # Sigmoid uses a stable expression to avoid overflow for extreme logits.
        bounded_action = float(np.clip(values[-1], -60.0 / cash_action_scale,
                                       60.0 / cash_action_scale))
        cash_logit = float(np.clip(
            cash_action_scale * bounded_action + cash_action_bias, -60.0, 60.0
        ))
        cash = float(1.0 / (1.0 + np.exp(-cash_logit)))
    invested = 1.0 - cash
    output = np.zeros(asset_count + 1, dtype=float)
    output[-1] = cash
    nonbenchmark = np.arange(asset_count) != benchmark_index
    if nonbenchmark.any():
        # Bound logit differences before scaling; the action space itself is
        # [-1,1], but this remains numerically safe for finite external inputs.
        bounded = np.clip(values[:-1], -20.0, 20.0)
        relative = (bounded[nonbenchmark] - bounded[benchmark_index]) / temperature
        strongest = float(np.max(relative))
        margin = gate_sharpness * (strongest - advantage_threshold)
        gate = 0.5 * (1.0 + np.tanh(0.5 * margin))
        active_fraction = active_max_fraction * gate
        preferences = normalize_long_only_weights(
            bounded[nonbenchmark], temperature=temperature
        )
        output[:-1][nonbenchmark] = invested * active_fraction * preferences
        output[benchmark_index] = invested * (1.0 - active_fraction)
    else:
        output[benchmark_index] = invested
    # Correct only floating-point summation error; avoid altering cash intent.
    output[benchmark_index] += 1.0 - float(output.sum())
    return output
