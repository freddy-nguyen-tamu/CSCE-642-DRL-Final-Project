from __future__ import annotations

import pandas as pd

from rl_trading.features.momentum import add_momentum_features
from rl_trading.features.returns import add_return_features
from rl_trading.features.volatility import add_volatility_features


def build_features(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """Build baseline features and keep order explicit."""
    result = add_return_features(data)
    result = add_momentum_features(result)
    result = add_volatility_features(result)

    return result
