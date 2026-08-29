from typing import Any
from rl_trading.agents.ppo_agent import PPOAgent
from rl_trading.agents.sac_agent import SACAgent
from rl_trading.agents.td3_agent import TD3Agent
REGISTRY={"ppo":PPOAgent,"sac":SACAgent,"td3":TD3Agent}
def create_agent(name: str, config: dict[str,Any]):
    if name not in REGISTRY: raise ValueError(f"Unknown agent: {name}")
    return REGISTRY[name](config)
def load_agent(name: str, config: dict[str,Any], path, environment=None): return create_agent(name,config).load(path,environment)
