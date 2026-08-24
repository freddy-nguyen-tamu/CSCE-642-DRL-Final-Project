import operator
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class PortfolioEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, data: Any, config: dict[str, Any]):
        super().__init__()

        self.data = data
        self.config = config

        # TODO and derive dimensions from processed data.
        observation_size = 1
        action_size = 1

        self.observation_space = spaces.Box(
            low=operator.neg(float("inf")),
            high=float("inf"),
            shape=(observation_size,),
            dtype=np.float32,
        )

        self.action_space = spaces.Box(
            low=operator.neg(1.0),
            high=1.0,
            shape=(action_size,),
            dtype=np.float32,
        )

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ):
        super().reset(seed=seed)

        # TODO and initialize portfolio state.
        # TODO but keep evaluation behavior identical.
        # TODO therefore return the first observation.
        raise NotImplementedError

    def step(self, action):
        # TODO and normalize target weights.
        # TODO and execute at the next valid timestamp.
        # TODO and apply costs slippage and accounting.
        # TODO but never use unavailable future prices.
        # TODO therefore return Gymnasium step values.
        raise NotImplementedError
