import pandas as pd

from rl_trading.data.schemas import REQUIRED_MARKET_COLUMNS


def validate_market_data(data: pd.DataFrame):
    """Validate market data and fail before training."""
    missing = [
        column
        for column in REQUIRED_MARKET_COLUMNS
        if column not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing market columns: {missing}")

    if data.empty:
        raise ValueError("Market data is empty")
