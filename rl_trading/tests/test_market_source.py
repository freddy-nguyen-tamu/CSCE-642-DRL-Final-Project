from __future__ import annotations

import json

from rl_trading.data.sources import market_source


def test_alpaca_source_follows_pagination_and_normalizes(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setenv(
        "ALPACA_API_KEY_ID",
        "k",
    )
    monkeypatch.setenv(
        "ALPACA_API_SECRET_KEY",
        "s",
    )
    calls = []

    def fake(
        url,
        headers=None,
        params=None,
    ):
        calls.append(dict(params))
        token = params.get("page_token")
        if not token:
            return {
                "bars": {
                    "SPY": [
                        {
                            "t": "2025-01-02T05:00:00Z",
                            "o": 100,
                            "h": 102,
                            "l": 99,
                            "c": 101,
                            "v": 1000,
                        }
                    ]
                },
                "next_page_token": "next",
            }
        return {
            "bars": {
                "QQQ": [
                    {
                        "t": "2025-01-02T05:00:00Z",
                        "o": 200,
                        "h": 203,
                        "l": 199,
                        "c": 202,
                        "v": 2000,
                    }
                ]
            },
            "next_page_token": None,
        }

    monkeypatch.setattr(
        market_source,
        "get_json",
        fake,
    )

    frame = market_source.fetch_market_data(
        [
            "SPY",
            "QQQ",
        ],
        "2025-01-01",
        "2025-01-03",
        tmp_path,
        feed="iex",
        adjustment="all",
    )

    assert len(calls) == 2
    assert calls[1]["page_token"] == "next"
    assert set(frame["symbol"]) == {
        "SPY",
        "QQQ",
    }

    metadata = json.loads(
        (
            tmp_path / "market_metadata.json"
        ).read_text(encoding="utf_8")
    )
    assert metadata["adjustment"] == "all"
    assert metadata["actual_feed"] == "iex"
    assert metadata["pages"] == 2
