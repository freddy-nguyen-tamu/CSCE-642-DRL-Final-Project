from __future__ import annotations
import pandas as pd
def build_walk_forward_windows(data: pd.DataFrame, *, initial_train_end: str, test_months: int=6):
    if test_months<1: raise ValueError("test_months must be positive")
    ts=pd.to_datetime(data["timestamp"]); start=pd.Timestamp(initial_train_end); last=ts.max(); windows=[]
    while start < last:
        test_start=start+pd.Timedelta(days=1); test_end=min(start+pd.DateOffset(months=test_months),last)
        train=data[ts<=start].copy(); test=data[(ts>=test_start)&(ts<=test_end)].copy()
        if not train.empty and not test.empty: windows.append({"train_end":start,"test_start":test_start,"test_end":test_end,"train":train,"test":test})
        start=test_end
    return windows
