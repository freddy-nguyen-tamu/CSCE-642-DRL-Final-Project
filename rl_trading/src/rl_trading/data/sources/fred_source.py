from pathlib import Path

import pandas as pd


def fetch_macro_data(
    series_ids: list[str],
    start_date: str,
    end_date: str,
    output_dir: Path,
):
    """Fetch macro data and preserve information timing."""
    # TODO and add FRED retrieval.
    # TODO but avoid future revised values.
    # TODO therefore preserve release availability.
    raise NotImplementedError
