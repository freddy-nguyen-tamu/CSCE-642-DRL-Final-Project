import pandas as pd


def chronological_split(
    data: pd.DataFrame,
    train_end: str,
    validation_end: str,
):
    """Split chronologically and avoid random sampling."""
    # TODO and create train validation and test sets.
    # TODO but never shuffle time series rows.
    # TODO therefore preserve temporal ordering.
    raise NotImplementedError
