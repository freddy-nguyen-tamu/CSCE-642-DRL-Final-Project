import numpy as np
from rl_trading.environments.portfolio_env import PortfolioEnv
def test_environment_action_includes_cash(small_market_data,environment_config):
    env=PortfolioEnv(small_market_data,environment_config); assert env.action_space.shape==(env.asset_count+1,)
def test_agent_can_target_mostly_cash(small_market_data,environment_config):
    cfg=dict(environment_config); cfg["action_softmax_temperature"]=0.1; env=PortfolioEnv(small_market_data,cfg); env.reset(); action=np.full(env.action_space.shape,-1.0,dtype=np.float32); action[-1]=1.0; _,_,_,_,info=env.step(action); assert info["target_cash_weight"]>0.95; assert info["cash"]>0.90*info["portfolio_value"]
