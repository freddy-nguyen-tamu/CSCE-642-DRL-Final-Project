import numpy as np


def normalize_long_only_weights(action: np.ndarray):
    """Normalize weights and enforce long only allocation."""
    shifted = np.subtract(action, np.max(action))
    exp_values = np.exp(shifted)
    weights = exp_values / exp_values.sum()
    return weights
