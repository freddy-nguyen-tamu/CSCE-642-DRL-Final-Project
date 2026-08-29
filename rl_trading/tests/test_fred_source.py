from __future__ import annotations

import pandas as pd

from rl_trading.data.sources import fred_source


def test_fred_source_requests_initial_release_only(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setenv(
        "FRED_API_KEY",
        "k",
    )
    seen = []

    def fake(
        url,
        params=None,
    ):
        seen.append(dict(params))
        return {
            "observations": [
                {
                    "date": "2020-01-01",
                    "realtime_start": "2020-02-01",
                    "value": "1.5",
                }
            ]
        }

    monkeypatch.setattr(
        fred_source,
        "get_json",
        fake,
    )

    frame = fred_source.fetch_macro_data(
        [
            "DFF",
            "UNRATE",
        ],
        "2020-01-01",
        "2020-12-31",
        tmp_path,
        release_lag_business_days=1,
    )

    assert all(
        request["output_type"] == 4
        for request in seen
    )
    assert all(
        request["realtime_start"]
        == fred_source.FULL_REALTIME_START
        for request in seen
    )
    assert all(
        request["realtime_end"] == "2020-12-31"
        for request in seen
    )
    assert "DFF" in frame
    assert "UNRATE" in frame
    assert (
        frame["available_at"].min()
        > pd.Timestamp("2020-02-01")
    )
