from pathlib import Path

import pandas as pd


def download_all_data(
    symbols: list[str],
    start_date: str,
    end_date: str,
    raw_dir: Path,
):
    """Download sources and keep source logic isolated."""
    # TODO and call configured source adapters.
    # TODO but keep source failures explicit.
    # TODO therefore return named dataframes.
    raise NotImplementedError
