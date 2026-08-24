from pathlib import Path
from typing import Any

from rl_trading.agents.base import BaseAgent


class SACAgent(BaseAgent):

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.model = None

    def train(self, environment: Any):
        """Train SAC and keep settings external."""
        # TODO and initialize SAC from config.
        raise NotImplementedError

    def predict(self, observation: Any):
        """Predict actions and use deterministic evaluation."""
        # TODO and call the trained model.
        raise NotImplementedError

    def save(self, path: Path):
        """Save SAC and reject missing models."""
        # TODO and save the trained model.
        raise NotImplementedError
