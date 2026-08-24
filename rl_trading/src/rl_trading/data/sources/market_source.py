from pathlib import Path

import pandas as pd


def fetch_market_data(
    symbols: list[str],
    start_date: str,
    end_date: str,
    output_dir: Path,
):
    """Fetch market data and keep raw responses unchanged."""
    # TODO and implement the selected market API.
    # TODO but do not calculate features here.
    # TODO therefore return normalized raw rows.
    raise NotImplementedError
