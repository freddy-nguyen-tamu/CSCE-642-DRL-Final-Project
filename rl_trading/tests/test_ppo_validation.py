from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from rl_trading.evaluation.metrics import calculate_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "run_ppo_validation.py"
CONDITIONS = {
    "return_only": (0.0, 0.0),
    "turnover_only": (0.001, 0.0),
    "drawdown_only": (0.0, 0.001),
    "both_penalties": (0.001, 0.001),
}
SUMMARY_COLUMNS = [
    "condition",
    "seed",
    "turnover_penalty",
    "drawdown_penalty",
    "best_validation_timestep",
    "stopped_at",
    "sharpe_ratio",
    "total_return",
    "maximum_drawdown",
    "turnover",
]
PROTECTED_DATASETS = {"final_test.csv", "final_pretest.csv"}


def _write_development_fixtures(dataset_dir: Path) -> None:
    data_config = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "data.yaml").read_text(encoding="utf-8")
    )
    environment_config = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "environment.yaml").read_text(
            encoding="utf-8"
        )
    )
    symbols = data_config["symbols"]
    feature_columns = environment_config["feature_columns"]
    assert len(symbols) == 10
    assert len(feature_columns) == 29

    market_rows: list[dict[str, object]] = []
    for split, year in (("train", 2022), ("validation", 2024)):
        dates = pd.bdate_range(f"{year}-01-03", periods=24)
        for day_index, timestamp in enumerate(dates):
            for symbol_index, symbol in enumerate(symbols):
                # A deterministic trend plus small oscillation keeps returns
                # non-flat across assets and avoids undefined Sharpe estimates.
                base = 40.0 + 7.0 * symbol_index
                close = (
                    base
                    + 0.08 * day_index * (1 + symbol_index / 10.0)
                    + 0.35 * np.sin((day_index + 1) * (symbol_index + 1) / 5.0)
                )
                open_price = close * (0.998 + 0.0002 * ((day_index + symbol_index) % 5))
                row: dict[str, object] = {
                    "timestamp": timestamp.strftime("%Y-%m-%d"),
                    "symbol": symbol,
                    "open": open_price,
                    "high": max(open_price, close) + 0.2,
                    "low": min(open_price, close) - 0.2,
                    "close": close,
                    "volume": 1000.0 + 11.0 * day_index + 37.0 * symbol_index,
                }
                for feature_index, feature in enumerate(feature_columns):
                    row[feature] = (
                        0.01 * (feature_index + 1)
                        + 0.0003 * day_index
                        + 0.0007 * symbol_index
                        + 0.00001 * day_index * symbol_index
                    )
                market_rows.append(row)

        frame = pd.DataFrame(market_rows)
        # Keep only the current split's rows in its file; the CLI receives
        # explicit training and validation inputs.
        if split == "train":
            frame.to_csv(dataset_dir / "development_train.csv", index=False)
        else:
            frame.to_csv(dataset_dir / "development_validation.csv", index=False)
        market_rows.clear()


def _run_cli(
    run_id: str,
    dataset_dir: Path,
    results_dir: Path,
) -> subprocess.CompletedProcess[str]:
    # The audit hook runs inside the CLI interpreter, so a future accidental
    # attempt to read either holdout file fails the integration test directly.
    audit_wrapper = "\n".join(
        [
            "import os, runpy, sys",
            "protected = {'final_test.csv', 'final_pretest.csv'}",
            "def guard(event, args):",
            "    if event == 'open' and args and isinstance(",
            "        args[0], (str, bytes, os.PathLike)\n    ):",
            "        if os.path.basename(os.fsdecode(args[0])) in protected:",
            "            raise AssertionError('holdout dataset access is forbidden')",
            "sys.addaudithook(guard)",
            (
                f"sys.argv = [{str(SCRIPT_PATH)!r}, '--run-id', {run_id!r}, "
                f"'--profile', 'smoke', '--dataset-dir', {str(dataset_dir)!r}, "
                f"'--results-dir', {str(results_dir)!r}]"
            ),
            f"runpy.run_path({str(SCRIPT_PATH)!r}, run_name='__main__')",
        ]
    )
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    return subprocess.run(
        [sys.executable, "-c", audit_wrapper],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


def _load_result(results_dir: Path, run_id: str) -> tuple[dict, pd.DataFrame, Path]:
    run_dir = results_dir / run_id
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    summary = pd.read_csv(run_dir / "validation_summary.csv")
    return manifest, summary, run_dir


def _assert_complete_result(
    results_dir: Path,
    run_id: str,
    dataset_dir: Path,
) -> tuple[dict, pd.DataFrame, Path]:
    manifest, summary, run_dir = _load_result(results_dir, run_id)
    assert manifest["status"] == "complete"
    assert manifest["stage"] == "validation"
    assert set(manifest["inputs"]) == {
        "development_train",
        "development_validation",
    }
    assert manifest["config"]
    assert manifest["runtime"]
    assert manifest["seeds"] == [7]
    assert manifest["conditions"] == {
        name: {
            "turnover_penalty": turnover,
            "drawdown_penalty": drawdown,
        }
        for name, (turnover, drawdown) in CONDITIONS.items()
    }
    assert set(SUMMARY_COLUMNS).issubset(summary.columns)
    assert len(summary) == 4
    assert set(summary["condition"]) == set(CONDITIONS)
    assert set(summary["seed"]) == {7}
    assert np.isfinite(summary[SUMMARY_COLUMNS[6:]].to_numpy(dtype=float)).all()
    assert set(summary["best_validation_timestep"]) <= {32, 64}
    assert set(summary["stopped_at"]) == {64}

    for input_name, year in (
        ("development_train", "2022"),
        ("development_validation", "2024"),
    ):
        input_metadata = manifest["inputs"][input_name]
        input_path = dataset_dir / f"{input_name}.csv"
        assert input_metadata["sha256"] == hashlib.sha256(
            input_path.read_bytes()
        ).hexdigest()
        assert input_metadata["start"][:4] == year
        assert input_metadata["end"][:4] == year
        assert input_metadata["sessions"] == 24

    for condition, (turnover, drawdown) in CONDITIONS.items():
        row = summary.loc[summary["condition"] == condition].iloc[0]
        assert row["turnover_penalty"] == turnover
        assert row["drawdown_penalty"] == drawdown
        pair_dir = run_dir / "conditions" / condition / "seed_7"
        checkpoint = pair_dir / "best_model.zip"
        assert run_dir / row["checkpoint"] == checkpoint
        assert row["checkpoint_sha256"] == hashlib.sha256(
            checkpoint.read_bytes()
        ).hexdigest()
        assert (pair_dir / "validation_curve.csv").is_file()
        assert (pair_dir / "validation_history.csv").is_file()
        curve = pd.read_csv(pair_dir / "validation_curve.csv")
        assert set(curve["timestep"]) == {32, 64}
        best_record = curve.loc[
            curve["timestep"] == row["best_validation_timestep"]
        ].iloc[0]
        np.testing.assert_allclose(
            row["best_validation_sharpe"],
            [best_record["sharpe_ratio"], row["sharpe_ratio"]],
            rtol=1e-7,
            atol=1e-9,
        )
        history = pd.read_csv(pair_dir / "validation_history.csv")
        assert set(pd.to_datetime(history["timestamp"]).dt.year) == {2024}
        history_metrics = calculate_metrics(history)
        np.testing.assert_allclose(
            [row[metric] for metric in SUMMARY_COLUMNS[6:]],
            [history_metrics[metric] for metric in SUMMARY_COLUMNS[6:]],
            rtol=1e-7,
            atol=1e-9,
        )

    for dataset_name in PROTECTED_DATASETS:
        assert not (dataset_dir / dataset_name).exists()
        assert not list(results_dir.rglob(dataset_name))
    return manifest, summary, run_dir


def test_ppo_validation_cli_smoke_is_reproducible_and_holdout_safe(
    tmp_path: Path,
) -> None:
    dataset_dir = tmp_path / "datasets"
    results_dir = tmp_path / "results"
    dataset_dir.mkdir()
    results_dir.mkdir()
    _write_development_fixtures(dataset_dir)

    train = pd.read_csv(dataset_dir / "development_train.csv")
    validation = pd.read_csv(dataset_dir / "development_validation.csv")
    assert len(train) == 10 * 24
    assert len(validation) == 10 * 24
    assert set(train["timestamp"].str[:4]) == {"2022"}
    assert set(validation["timestamp"].str[:4]) == {"2024"}
    assert train["symbol"].nunique() == validation["symbol"].nunique() == 10

    first = _run_cli("smoke-first", dataset_dir, results_dir)
    assert first.returncode == 0, first.stdout + first.stderr
    _, first_summary, first_dir = _assert_complete_result(
        results_dir, "smoke-first", dataset_dir
    )

    first_manifest_bytes = (first_dir / "manifest.json").read_bytes()
    duplicate = _run_cli("smoke-first", dataset_dir, results_dir)
    assert duplicate.returncode != 0
    assert (first_dir / "manifest.json").read_bytes() == first_manifest_bytes

    second = _run_cli("smoke-repeat", dataset_dir, results_dir)
    assert second.returncode == 0, second.stdout + second.stderr
    _, second_summary, _ = _assert_complete_result(
        results_dir, "smoke-repeat", dataset_dir
    )

    ordered_first = first_summary.sort_values("condition").reset_index(drop=True)
    ordered_second = second_summary.sort_values("condition").reset_index(drop=True)
    pd.testing.assert_frame_equal(
        ordered_first[SUMMARY_COLUMNS[:6]],
        ordered_second[SUMMARY_COLUMNS[:6]],
        check_exact=True,
    )
    np.testing.assert_allclose(
        ordered_first[SUMMARY_COLUMNS[6:]].to_numpy(dtype=float),
        ordered_second[SUMMARY_COLUMNS[6:]].to_numpy(dtype=float),
        rtol=1e-7,
        atol=1e-9,
        equal_nan=True,
    )
