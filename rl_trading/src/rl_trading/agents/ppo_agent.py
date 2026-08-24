from pathlib import Path
from typing import Any

from rl_trading.agents.base import BaseAgent


class PPOAgent(BaseAgent):

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.model = None

    def train(self, environment: Any):
        """Train PPO and keep settings external."""
        # TODO and initialize PPO from config.
        # TODO but do not hardcode experiment values.
        # TODO therefore keep experiments reproducible.
        raise NotImplementedError

    def predict(self, observation: Any):
        """Predict actions and use deterministic evaluation."""
        # TODO and call the trained model.
        raise NotImplementedError

    def save(self, path: Path):
        """Save PPO and reject missing models."""
        # TODO and save the trained model.
        raise NotImplementedError
