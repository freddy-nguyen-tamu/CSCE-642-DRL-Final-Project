import pandas as pd


def align_sources(
    market: pd.DataFrame,
    macro: pd.DataFrame | None = None,
    fundamentals: pd.DataFrame | None = None,
):
    """Align sources and respect information availability."""
    # TODO and merge only information known at each timestamp.
    # TODO but never expose later revisions or filings.
    # TODO therefore enforce point in time joins.
    raise NotImplementedError
