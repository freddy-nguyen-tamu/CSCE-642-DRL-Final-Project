from __future__ import annotations
import numpy as np

def normalize_long_only_weights(action: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    values=np.asarray(action,dtype=float)
    if values.ndim!=1: raise ValueError("Action must be one dimensional")
    if values.size==0: raise ValueError("Action must not be empty")
    if not np.isfinite(values).all(): raise ValueError("Action must contain finite values")
    if not np.isfinite(temperature) or temperature<=0: raise ValueError("temperature must be positive")
    shifted=(values-np.max(values))/temperature; exp=np.exp(shifted); return exp/exp.sum()
