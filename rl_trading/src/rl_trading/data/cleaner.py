import pandas as pd


def clean_market_data(data: pd.DataFrame):
    """Clean market data and preserve original timestamps."""
    # TODO and sort by symbol and timestamp.
    # TODO but never fill values from future rows.
    # TODO therefore preserve chronological validity.
    raise NotImplementedError


def clean_macro_data(data: pd.DataFrame):
    """Clean macro data and preserve release timing."""
    # TODO and normalize date columns.
    # TODO but avoid future leakage.
    # TODO therefore retain availability dates.
    raise NotImplementedError
