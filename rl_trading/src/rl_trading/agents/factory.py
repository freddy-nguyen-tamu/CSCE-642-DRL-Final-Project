from typing import Any

from rl_trading.agents.ppo_agent import PPOAgent
from rl_trading.agents.sac_agent import SACAgent
from rl_trading.agents.td3_agent import TD3Agent


def create_agent(name: str, config: dict[str, Any]):
    """Create agents and centralize selection."""
    registry = {
        "ppo": PPOAgent,
        "sac": SACAgent,
        "td3": TD3Agent,
    }

    if name not in registry:
        raise ValueError(f"Unknown agent: {name}")

    return registry[name](config)
