from __future__ import annotations
import pandas as pd

def add_correlation_features(data: pd.DataFrame, benchmark_symbol: str = "SPY") -> pd.DataFrame:
    out=data.copy(); panel=out.pivot(index="timestamp",columns="symbol",values="close").sort_index(); ret=panel.pct_change(fill_method=None)
    if benchmark_symbol not in ret.columns: raise ValueError(f"Missing benchmark symbol: {benchmark_symbol}")
    rows=[]
    for symbol in ret.columns:
        rows.append(pd.DataFrame({"timestamp":ret.index,"symbol":symbol,"corr_spy_20d":ret[symbol].rolling(20,min_periods=20).corr(ret[benchmark_symbol]),"corr_spy_60d":ret[symbol].rolling(60,min_periods=60).corr(ret[benchmark_symbol])}))
    corr=pd.concat(rows,ignore_index=True)
    return out.merge(corr,on=["timestamp","symbol"],how="left",validate="one_to_one")
