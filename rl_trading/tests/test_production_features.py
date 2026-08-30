import numpy as np, pandas as pd
from rl_trading.features.pipeline import build_features
def _data():
    dates=pd.date_range("2020-01-01",periods=260,freq="D"); rows=[]
    for i,d in enumerate(dates):
        for s,b,m in [("SPY",100,.2),("QQQ",150,.3)]:
            c=b+m*i+np.sin(i/9); rows.append({"timestamp":d,"symbol":s,"open":c-.1,"high":c+.5,"low":c-.5,"close":c,"volume":1000+i,"DFF":1.0,"DGS10":2.0,"UNRATE":4.0,"CPIAUCSL":250+i*.1,"INDPRO":100+i*.03})
    return pd.DataFrame(rows)
def test_production_features_exist():
    f=build_features(_data()); expected={"rsi_14","macd_ratio","atr_14_ratio","volume_z_20","drawdown_60d","corr_spy_20d","corr_spy_60d","yield_spread"}; assert expected.issubset(f.columns)
def test_future_mutation_does_not_change_past_production_features():
    d=_data(); a=build_features(d); cutoff=d.timestamp.max()-pd.to_timedelta(5, unit="D"); d.loc[d.timestamp>d.timestamp.max()-pd.to_timedelta(2, unit="D"),"close"]*=5; b=build_features(d); cols=["rsi_14","macd_ratio","atr_14_ratio","drawdown_60d","corr_spy_20d"]; pd.testing.assert_frame_equal(a[a.timestamp<=cutoff][["timestamp","symbol",*cols]].reset_index(drop=True),b[b.timestamp<=cutoff][["timestamp","symbol",*cols]].reset_index(drop=True))
