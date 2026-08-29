from __future__ import annotations
import pandas as pd
from rl_trading.evaluation.metrics import calculate_metrics
def run_stress_tests(portfolio_history: pd.DataFrame, periods: dict[str,tuple[str,str]]):
    rows=[]; h=portfolio_history.copy(); h["timestamp"]=pd.to_datetime(h["timestamp"])
    for name,(start,end) in periods.items():
        part=h[(h.timestamp>=pd.Timestamp(start))&(h.timestamp<=pd.Timestamp(end))]
        if len(part)>=2: rows.append({"period":name,"start":start,"end":end,**calculate_metrics(part)})
    return pd.DataFrame(rows)
