from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from rl_trading.config.loader import load_yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.contract
def test_data_config_has_real_symbol_list() -> None:
    config = load_yaml(
        PROJECT_ROOT / "configs" / "data.yaml"
    )

    assert isinstance(
        config["symbols"],
        list,
    )

    assert config["symbols"][:2] == [
        "SPY",
        "QQQ",
    ]

    assert len(config["symbols"]) == 10, (
        "Expected the configured ten ETF universe "
        f"but received {config['symbols']}"
    )


@pytest.mark.contract
def test_data_config_dates_are_parseable_strings() -> None:
    config = load_yaml(
        PROJECT_ROOT / "configs" / "data.yaml"
    )

    assert isinstance(
        config["start_date"],
        str,
    )

    assert isinstance(
        config["end_date"],
        str,
    )

    assert pd.Timestamp(
        config["start_date"]
    ) < pd.Timestamp(
        config["end_date"]
    )


@pytest.mark.contract
def test_experiment_config_uses_lists() -> None:
    config = load_yaml(
        PROJECT_ROOT
        / "configs"
        / "experiment.yaml"
    )

    assert config["default_profile"] == "laptop"

    assert config["seeds"] == [
        7,
        42,
        100,
    ]

    assert config["profiles"]["research"]["seeds"] == [
        1,
        7,
        21,
        42,
        100,
    ]

    assert config["agents"] == [
        "ppo",
        "sac",
        "td3",
    ]

    assert "equal_weight" in config["baselines"]


@pytest.mark.unit
def test_load_yaml_rejects_empty_file(
    tmp_path: Path,
) -> None:
    file_path = tmp_path / "empty.yaml"
    file_path.write_text(
        "",
        encoding="utf_8",
    )

    with pytest.raises(
        ValueError,
        match="Empty configuration",
    ):
        load_yaml(file_path)
