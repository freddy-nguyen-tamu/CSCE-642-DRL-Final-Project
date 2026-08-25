from __future__ import annotations

import numpy as np


def normalize_long_only_weights(
    action: np.ndarray,
) -> np.ndarray:
    """Normalize weights and enforce long only allocation."""
    values = np.asarray(
        action,
        dtype=float,
    )

    if values.ndim != 1:
        raise ValueError("Action must be one dimensional")

    if values.size == 0:
        raise ValueError("Action must not be empty")

    if not np.isfinite(values).all():
        raise ValueError("Action must contain finite values")

    shifted = values - np.max(values)
    exp_values = np.exp(shifted)
    weights = exp_values / exp_values.sum()

    return weights
