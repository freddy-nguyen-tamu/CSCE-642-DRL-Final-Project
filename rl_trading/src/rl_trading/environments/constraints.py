
from __future__ import annotations
import numpy as np

def normalize_long_only_weights(action: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    values=np.asarray(action,dtype=float)
    if values.ndim!=1: raise ValueError("Action must be one dimensional")
    if values.size==0: raise ValueError("Action must not be empty")
    if not np.isfinite(values).all(): raise ValueError("Action must contain finite values")
    if not np.isfinite(temperature) or temperature<=0: raise ValueError("temperature must be positive")
    shifted=(values-np.max(values))/temperature; exp=np.exp(shifted); return exp/exp.sum()


def cap_risky_weights(full_weights: np.ndarray, max_asset_weight: float) -> np.ndarray:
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

    assets = np.minimum(weights[:-1], max_asset_weight)
    excess = float((weights[:-1] - assets).sum())
    # Iterative capped redistribution, respecting the proportions of still-
    # eligible assets. If every asset is capped, excess remains in cash.
    for _ in range(len(assets)):
        if excess <= 1e-12:
            break
        room = np.maximum(max_asset_weight - assets, 0.0)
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
