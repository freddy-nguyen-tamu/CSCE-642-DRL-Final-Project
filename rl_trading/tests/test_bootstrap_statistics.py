import pandas as pd
from rl_trading.evaluation.bootstrap import moving_block_bootstrap_mean
def test_positive_series_has_positive_ci():
    result=moving_block_bootstrap_mean(pd.Series([.01]*100),samples=200,block_size=10,seed=1); assert result["ci_lower"]>0
