
from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
from stable_baselines3 import PPO
from rl_trading.agents.base import BaseAgent

class PPOAgent(BaseAgent):
    def __init__(self, config: dict[str, Any]): self.config=dict(config); self.model: PPO | None=None
    def train(self, environment: Any, *, total_timesteps: int | None=None, callback=None, reset_num_timesteps: bool=True):
        steps=int(total_timesteps if total_timesteps is not None else self.config.get("total_timesteps",100000))
        if steps<=0: raise ValueError("total_timesteps must be positive")
        if self.model is None:
            self.model=PPO(
            "MlpPolicy", environment,
            learning_rate=self.config.get("learning_rate", 0.0003),
            n_steps=self.config.get("n_steps", 2048),
            batch_size=self.config.get("batch_size", 64),
            gamma=self.config.get("gamma", 0.99),
            gae_lambda=self.config.get("gae_lambda", 0.95),
            ent_coef=self.config.get("ent_coef", 0.0),
            clip_range=self.config.get("clip_range", 0.2),
            target_kl=self.config.get("target_kl"),
            seed=self.config.get("seed"), policy_kwargs=self.config.get("policy_kwargs"), device=self.config.get("device","cpu"), verbose=int(self.config.get("verbose",0)))
        self.model.learn(total_timesteps=steps,callback=callback,reset_num_timesteps=reset_num_timesteps)
        return self
    def predict(self, observation: Any):
        if self.model is None: raise RuntimeError("PPO model has not been trained")
        action,_=self.model.predict(observation,deterministic=True); return np.asarray(action,dtype=np.float32)
    def save(self,path: Path):
        if self.model is None: raise RuntimeError("PPO model has not been trained")
        p=Path(path); p=p if p.suffix==".zip" else p.with_suffix(".zip"); p.parent.mkdir(parents=True,exist_ok=True); self.model.save(str(p)); return p
    def load(self,path: Path, environment: Any | None=None):
        self.model=PPO.load(str(path),env=environment,device=self.config.get("device","cpu")); return self
