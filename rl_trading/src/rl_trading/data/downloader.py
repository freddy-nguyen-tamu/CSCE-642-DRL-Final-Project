from __future__ import annotations
from pathlib import Path
from rl_trading.data.sources.market_source import fetch_market_data
from rl_trading.data.sources.fred_source import fetch_macro_data

def download_all_data(symbols, start_date, end_date, raw_dir: Path, *, market_feed="iex", market_adjustment="all", macro_series=None, macro_release_lag_business_days=1):
    raw_dir=Path(raw_dir); market_dir=raw_dir/"market"; macro_dir=raw_dir/"macro"
    market=fetch_market_data(symbols,start_date,end_date,market_dir,feed=market_feed,adjustment=market_adjustment)
    macro=fetch_macro_data(list(macro_series or []),start_date,end_date,macro_dir,release_lag_business_days=macro_release_lag_business_days) if macro_series else None
    return {"market":market,"macro":macro}
