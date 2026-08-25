from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from rl_trading.utils.reproducibility import (
    set_seed,
)


@pytest.mark.reproducibility
def test_set_seed_repeats_random_streams() -> None:
    set_seed(42)

    first_python = random.random()
    first_numpy = np.random.random()
    first_torch = torch.rand(1).item()

    set_seed(42)

    second_python = random.random()
    second_numpy = np.random.random()
    second_torch = torch.rand(1).item()

    assert first_python == second_python
    assert first_numpy == second_numpy
    assert first_torch == second_torch
