import pandas as pd


def bootstrap_performance(
    returns: pd.Series,
    samples: int = 1000,
):
    """Bootstrap results and quantify uncertainty."""
    # TODO and use a time aware resampling method.
    # TODO but preserve dependence where possible.
    # TODO therefore estimate confidence ranges.
    raise NotImplementedError
