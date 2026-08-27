from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import SAC

from rl_trading.agents.base import BaseAgent


class SACAgent(BaseAgent):

    def __init__(
        self,
        config: dict[str, Any],
    ) -> None:
        self.config = dict(config)
        self.model: SAC | None = None

    def train(
        self,
        environment: Any,
    ) -> None:
        """Train SAC and keep settings external."""
        total_timesteps = int(
            self.config.get(
                "total_timesteps",
                100000,
            )
        )

        if total_timesteps <= 0:
            raise ValueError(
                "total_timesteps must be positive"
            )

        self.model = SAC(
            "MlpPolicy",
            environment,
            learning_rate=float(
                self.config.get(
                    "learning_rate",
                    0.0003,
                )
            ),
            buffer_size=int(
                self.config.get(
                    "buffer_size",
                    1000000,
                )
            ),
            learning_starts=int(
                self.config.get(
                    "learning_starts",
                    100,
                )
            ),
            batch_size=int(
                self.config.get(
                    "batch_size",
                    256,
                )
            ),
            gamma=float(
                self.config.get(
                    "gamma",
                    0.99,
                )
            ),
            train_freq=int(
                self.config.get(
                    "train_freq",
                    1,
                )
            ),
            gradient_steps=int(
                self.config.get(
                    "gradient_steps",
                    1,
                )
            ),
            seed=self.config.get(
                "seed"
            ),
            policy_kwargs=self.config.get(
                "policy_kwargs"
            ),
            device=self.config.get(
                "device",
                "cpu",
            ),
            verbose=int(
                self.config.get(
                    "verbose",
                    0,
                )
            ),
        )

        self.model.learn(
            total_timesteps=total_timesteps
        )

    def predict(
        self,
        observation: Any,
    ) -> np.ndarray:
        """Predict actions and use deterministic evaluation."""
        if self.model is None:
            raise RuntimeError(
                "SAC model has not been trained"
            )

        action, _ = self.model.predict(
            observation,
            deterministic=True,
        )

        return np.asarray(
            action,
            dtype=np.float32,
        )

    def save(
        self,
        path: Path,
    ) -> Path:
        """Save SAC and reject missing models."""
        if self.model is None:
            raise RuntimeError(
                "SAC model has not been trained"
            )

        output_path = Path(path)

        if output_path.suffix != ".zip":
            output_path = (
                output_path.with_suffix(
                    ".zip"
                )
            )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.model.save(
            str(output_path)
        )

        return output_path