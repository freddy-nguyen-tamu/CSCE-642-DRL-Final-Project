import pandas as pd
from rl_trading.training.walk_forward import build_walk_forward_windows
def test_walk_forward_preserves_chronology():
    d=pd.DataFrame({"timestamp":pd.date_range("2020-01-01",periods=800,freq="D"),"x":range(800)}); w=build_walk_forward_windows(d,initial_train_end="2020-12-31",test_months=6); assert w; assert all(x["train"].timestamp.max()<x["test"].timestamp.min() for x in w)
