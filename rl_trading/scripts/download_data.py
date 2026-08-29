from __future__ import annotations

import os

from rl_trading.config.loader import load_yaml
from rl_trading.data.downloader import download_all_data
from rl_trading.utils.paths import CONFIG_DIR, PROJECT_ROOT


def main() -> None:
    config = load_yaml(CONFIG_DIR / "data.yaml")
    feed = os.environ.get(
        "ALPACA_DATA_FEED",
        config.get("market_feed", "iex"),
    )

    download_all_data(
        config["symbols"],
        config["start_date"],
        config["end_date"],
        PROJECT_ROOT / config["raw_dir"],
        market_feed=feed,
        market_adjustment=config.get(
            "market_adjustment",
            "all",
        ),
        macro_series=config.get(
            "macro_series",
            [],
        ),
        macro_release_lag_business_days=config.get(
            "macro_release_lag_business_days",
            1,
        ),
    )


if __name__ == "__main__":
    main()
