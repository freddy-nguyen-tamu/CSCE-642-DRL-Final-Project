import pandas as pd
import pytest

from rl_trading.data.validator import validate_market_data


def test_rejects_missing_market_columns():
    """Reject invalid input and fail before training."""
    data = pd.DataFrame({"close": [1.0]})

    with pytest.raises(ValueError):
        validate_market_data(data)
