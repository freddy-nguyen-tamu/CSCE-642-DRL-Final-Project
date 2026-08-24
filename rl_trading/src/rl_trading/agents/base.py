from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class BaseAgent(ABC):

    @abstractmethod
    def train(self, environment: Any):
        """Train the agent and preserve one interface."""
        raise NotImplementedError

    @abstractmethod
    def predict(self, observation: Any):
        """Predict actions and preserve one interface."""
        raise NotImplementedError

    @abstractmethod
    def save(self, path: Path):
        """Save state and preserve reproducibility."""
        raise NotImplementedError
