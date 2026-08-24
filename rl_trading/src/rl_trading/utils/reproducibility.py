import random

import numpy as np
import torch


def set_seed(seed: int):
    """Set common seeds and reduce accidental variance."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
