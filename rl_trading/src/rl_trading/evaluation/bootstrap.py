from __future__ import annotations

import numpy as np
import pandas as pd


def moving_block_bootstrap_mean(
    returns: pd.Series,
    *,
    samples: int = 5000,
    block_size: int = 20,
    confidence: float = 0.95,
    seed: int = 2026,
) -> dict[str, float | int]:
    """Estimate a mean-return confidence interval using moving blocks."""
    if samples < 1:
        raise ValueError("samples must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")

    values = pd.to_numeric(
        returns,
        errors="coerce",
    ).dropna().to_numpy(dtype=float)

    if len(values) < 2:
        raise ValueError("Need at least two returns")
    if not np.isfinite(values).all():
        raise ValueError("Returns must be finite")
    if block_size < 1 or block_size > len(values):
        raise ValueError("Invalid block_size")

    rng = np.random.default_rng(seed)
    starts = np.arange(
        0,
        len(values) - block_size + 1,
    )
    blocks_per_sample = int(
        np.ceil(len(values) / block_size)
    )
    means = np.empty(samples, dtype=float)

    for sample_index in range(samples):
        chosen = rng.choice(
            starts,
            size=blocks_per_sample,
            replace=True,
        )
        sample = np.concatenate(
            [
                values[
                    start : start + block_size
                ]
                for start in chosen
            ]
        )[: len(values)]
        means[sample_index] = float(sample.mean())

    alpha = (1.0 - confidence) / 2.0
    return {
        "mean": float(values.mean()),
        "ci_lower": float(np.quantile(means, alpha)),
        "ci_upper": float(
            np.quantile(means, 1.0 - alpha)
        ),
        "confidence": float(confidence),
        "samples": int(samples),
        "block_size": int(block_size),
        "seed": int(seed),
    }
