from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from rl_trading.data.sources.http import get_json
from rl_trading.data.validator import validate_market_data


URL = "https://data.alpaca.markets/v2/stocks/bars"


def _credentials() -> dict[str, str]:
    key = os.environ.get("ALPACA_API_KEY_ID")
    secret = os.environ.get("ALPACA_API_SECRET_KEY")
    if not key or not secret:
        raise RuntimeError(
            "ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY are required"
        )

    return {
        "APCA-API-KEY-ID": key,
        "APCA-API-SECRET-KEY": secret,
    }


def _normalize_bar_timestamp(value: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert(None)
    return timestamp.normalize()


def fetch_market_data(
    symbols: list[str],
    start_date: str,
    end_date: str,
    output_dir: Path,
    *,
    feed: str = "iex",
    adjustment: str = "all",
) -> pd.DataFrame:
    """Fetch paginated Alpaca daily bars and preserve source provenance."""
    requested_symbols = [
        str(symbol).strip().upper()
        for symbol in symbols
        if str(symbol).strip()
    ]
    if not requested_symbols:
        raise ValueError("symbols must not be empty")

    if len(set(requested_symbols)) != len(requested_symbols):
        raise ValueError("symbols must be unique")

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    base_params = {
        "symbols": ",".join(requested_symbols),
        "timeframe": "1Day",
        "start": start_date,
        "end": end_date,
        "limit": 10000,
        "adjustment": adjustment,
        "feed": feed,
        "sort": "asc",
    }

    rows: list[dict] = []
    page_token = None
    pages = 0

    while True:
        request_params = dict(base_params)
        if page_token:
            request_params["page_token"] = page_token

        payload = get_json(
            URL,
            headers=_credentials(),
            params=request_params,
        )
        pages += 1

        for symbol, bars in payload.get("bars", {}).items():
            for bar in bars:
                rows.append(
                    {
                        "timestamp": _normalize_bar_timestamp(
                            bar["t"]
                        ),
                        "symbol": str(symbol).upper(),
                        "open": bar["o"],
                        "high": bar["h"],
                        "low": bar["l"],
                        "close": bar["c"],
                        "volume": bar["v"],
                    }
                )

        page_token = payload.get("next_page_token")
        if not page_token:
            break

    if not rows:
        raise ValueError("Alpaca returned no market rows")

    frame = pd.DataFrame(rows).sort_values(
        ["timestamp", "symbol"],
        kind="stable",
    ).reset_index(drop=True)

    returned_symbols = set(frame["symbol"].astype(str))
    missing_symbols = sorted(
        set(requested_symbols).difference(returned_symbols)
    )
    if missing_symbols:
        raise ValueError(
            f"Alpaca returned no bars for symbols: {missing_symbols}"
        )

    validate_market_data(frame)

    frame.to_csv(
        output_dir / "market.csv",
        index=False,
    )

    metadata = {
        "provider": "alpaca",
        "endpoint": URL,
        "requested_feed": feed,
        "actual_feed": feed,
        "adjustment": adjustment,
        "timeframe": "1Day",
        "start_date": start_date,
        "end_date": end_date,
        "symbols": requested_symbols,
        "pages": pages,
        "rows": int(len(frame)),
        "first_timestamp": str(frame["timestamp"].min().date()),
        "last_timestamp": str(frame["timestamp"].max().date()),
    }
    (output_dir / "market_metadata.json").write_text(
        json.dumps(
            metadata,
            indent=2,
        ),
        encoding="utf_8",
    )

    return frame
