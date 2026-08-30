from __future__ import annotations

import os
from typing import Any


def configure_training_runtime(
    config: dict[str, Any],
) -> dict[str, Any]:
    """Apply conservative CPU thread limits for laptop training."""
    requested = int(config.get("cpu_threads", 0) or 0)
    if requested < 0:
        raise ValueError("cpu_threads must be nonnegative")

    if requested > 0:
        value = str(requested)
        for name in [
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ]:
            os.environ[name] = value

    try:
        import torch

        if requested > 0:
            torch.set_num_threads(requested)
        actual_threads = int(torch.get_num_threads())
        cuda_available = bool(torch.cuda.is_available())
        device = "cuda" if cuda_available else "cpu"
    except Exception:
        actual_threads = requested or 0
        cuda_available = False
        device = "cpu"

    return {
        "requested_cpu_threads": requested,
        "torch_threads": actual_threads,
        "cuda_available": cuda_available,
        "training_device": device,
    }
