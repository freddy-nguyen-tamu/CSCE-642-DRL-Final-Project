from __future__ import annotations

import pandas as pd

from rl_trading.config.loader import load_yaml
from rl_trading.data.dataset import build_research_dataset
from rl_trading.utils.paths import CONFIG_DIR, PROJECT_ROOT


def main() -> None:
    data_config = load_yaml(CONFIG_DIR / "data.yaml")
    experiment_config = load_yaml(
        CONFIG_DIR / "experiment.yaml"
    )
    environment_config = load_yaml(
        CONFIG_DIR / "environment.yaml"
    )

    raw_dir = PROJECT_ROOT / data_config["raw_dir"]
    market = pd.read_csv(
        raw_dir / "market" / "market.csv"
    )
    macro = pd.read_csv(
        raw_dir / "macro" / "macro.csv"
    )

    build_research_dataset(
        market,
        macro,
        feature_columns=environment_config[
            "feature_columns"
        ],
        train_start=experiment_config["train_start"],
        train_end=experiment_config["train_end"],
        validation_start=experiment_config[
            "validation_start"
        ],
        validation_end=experiment_config[
            "validation_end"
        ],
        test_start=experiment_config["test_start"],
        test_end=experiment_config["test_end"],
        output_dir=(
            PROJECT_ROOT
            / data_config["processed_dir"]
            / "research"
        ),
        benchmark_symbol=environment_config[
            "benchmark_symbol"
        ],
    )


if __name__ == "__main__":
    main()
