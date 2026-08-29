from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
from stable_baselines3 import TD3
from rl_trading.agents.base import BaseAgent

class TD3Agent(BaseAgent):
    def __init__(self, config: dict[str, Any]): self.config=dict(config); self.model: TD3 | None=None
    def train(self, environment: Any, *, total_timesteps: int | None=None, callback=None, reset_num_timesteps: bool=True):
        steps=int(total_timesteps if total_timesteps is not None else self.config.get("total_timesteps",100000))
        if steps<=0: raise ValueError("total_timesteps must be positive")
        if self.model is None:
            self.model=TD3(
            "MlpPolicy", environment,
            learning_rate=self.config.get("learning_rate", 0.001),
            buffer_size=self.config.get("buffer_size", 1000000),
            learning_starts=self.config.get("learning_starts", 100),
            batch_size=self.config.get("batch_size", 256),
            gamma=self.config.get("gamma", 0.99),
            tau=self.config.get("tau", 0.005),
            train_freq=self.config.get("train_freq", 1),
            gradient_steps=self.config.get("gradient_steps", 1),
            policy_delay=self.config.get("policy_delay", 2),
            seed=self.config.get("seed"), policy_kwargs=self.config.get("policy_kwargs"), device=self.config.get("device","cpu"), verbose=int(self.config.get("verbose",0)))
        self.model.learn(total_timesteps=steps,callback=callback,reset_num_timesteps=reset_num_timesteps)
        return self
    def predict(self, observation: Any):
        if self.model is None: raise RuntimeError("TD3 model has not been trained")
        action,_=self.model.predict(observation,deterministic=True); return np.asarray(action,dtype=np.float32)
    def save(self,path: Path):
        if self.model is None: raise RuntimeError("TD3 model has not been trained")
        p=Path(path); p=p if p.suffix==".zip" else p.with_suffix(".zip"); p.parent.mkdir(parents=True,exist_ok=True); self.model.save(str(p)); return p
    def load(self,path: Path, environment: Any | None=None):
        self.model=TD3.load(str(path),env=environment,device=self.config.get("device","cpu")); return self
