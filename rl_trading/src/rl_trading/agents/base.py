from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any
class BaseAgent(ABC):
    @abstractmethod
    def train(self, environment: Any, **kwargs): raise NotImplementedError
    @abstractmethod
    def predict(self, observation: Any): raise NotImplementedError
    @abstractmethod
    def save(self, path: Path): raise NotImplementedError
