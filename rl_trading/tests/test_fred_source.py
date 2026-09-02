
from __future__ import annotations

from datetime import timedelta

from collections import defaultdict

import pandas as pd
import pytest

from rl_trading.data.sources import fred_source


def test_fred_source_chunks_realtime_range_and_keeps_initial_releases(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setenv(
        "FRED_API_KEY",
        "k",
    )
    seen: list[dict] = []
    release_at = pd.Timestamp("2020-02-01")

    def fake(
        url,
        params=None,
    ):
        request = dict(params)
        seen.append(request)

        realtime_start = pd.Timestamp(
            request["realtime_start"]
        )
        realtime_end = pd.Timestamp(
            request["realtime_end"]
        )

        if realtime_start <= release_at <= realtime_end:
            value = (
                "1.5"
                if request["series_id"] == "DFF"
                else "3.5"
            )
            return {
                "observations": [
                    {
                        "date": "2020-01-01",
                        "realtime_start": "2020-02-01",
                        "value": value,
                    }
                ]
            }

        return {"observations": []}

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
        "2016-01-01",
        "2026-08-31",
        tmp_path,
        release_lag_business_days=1,
    )

    assert all(
        request["output_type"] == 4
        for request in seen
    )
    assert all(
        request["observation_start"] == "2016-01-01"
        for request in seen
    )
    assert all(
        request["observation_end"] == "2026-08-31"
        for request in seen
    )

    requests_by_series: dict[str, list[dict]] = defaultdict(list)
    for request in seen:
        requests_by_series[
            request["series_id"]
        ].append(request)

    assert set(requests_by_series) == {
        "DFF",
        "UNRATE",
    }

    for requests in requests_by_series.values():
        assert len(requests) > 1
        assert requests[0]["realtime_start"] == "2016-01-01"
        assert requests[-1]["realtime_end"] == "2026-08-31"

        previous_end = None
        for request in requests:
            realtime_start = pd.Timestamp(
                request["realtime_start"]
            )
            realtime_end = pd.Timestamp(
                request["realtime_end"]
            )
            inclusive_days = (
                realtime_end - realtime_start
            ).days + 1

            assert (
                inclusive_days
                <= fred_source.MAX_REALTIME_DAYS_PER_REQUEST
            )

            if previous_end is not None:
                assert (
                    realtime_start
                    == previous_end + timedelta(days=1)
                )

            previous_end = realtime_end

    assert "DFF" in frame
    assert "UNRATE" in frame
    assert (
        frame["available_at"].min()
        > pd.Timestamp("2020-02-01")
    )


def test_realtime_windows_cover_period_without_overlap() -> None:
    windows = fred_source._build_realtime_windows(
        "2016-01-01",
        "2026-08-31",
    )

    assert windows[0][0] == "2016-01-01"
    assert windows[-1][1] == "2026-08-31"

    previous_end = None
    for start, end in windows:
        start_at = pd.Timestamp(start)
        end_at = pd.Timestamp(end)

        assert (
            (end_at - start_at).days + 1
            <= fred_source.MAX_REALTIME_DAYS_PER_REQUEST
        )

        if previous_end is not None:
            assert start_at == previous_end + timedelta(days=1)

        previous_end = end_at


def test_realtime_windows_reject_reverse_dates() -> None:
    with pytest.raises(
        ValueError,
        match="start_date",
    ):
        fred_source._build_realtime_windows(
            "2026-01-01",
            "2025-01-01",
        )
