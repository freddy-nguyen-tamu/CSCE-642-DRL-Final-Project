from pathlib import Path

import pandas as pd


def fetch_fundamental_data(
    symbols: list[str],
    output_dir: Path,
):
    """Fetch filings and preserve filing availability dates."""
    # TODO and add SEC company facts retrieval.
    # TODO but do not join on period end alone.
    # TODO therefore keep filing dates.
    raise NotImplementedError
