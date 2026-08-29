from __future__ import annotations
import pandas as pd
from rl_trading.features.returns import add_return_features
from rl_trading.features.momentum import add_momentum_features
from rl_trading.features.volatility import add_volatility_features
from rl_trading.features.technical import add_technical_features
from rl_trading.features.correlations import add_correlation_features
from rl_trading.features.macro import add_macro_features

def build_features(data: pd.DataFrame, *, benchmark_symbol="SPY") -> pd.DataFrame:
    out=add_return_features(data); out=add_momentum_features(out); out=add_volatility_features(out); out=add_technical_features(out); out=add_correlation_features(out,benchmark_symbol); out=add_macro_features(out); return out
