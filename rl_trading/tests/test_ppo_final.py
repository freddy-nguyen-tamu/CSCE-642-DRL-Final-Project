from __future__ import annotations

import json
from itertools import product
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pytest

from rl_trading.config.loader import load_yaml
from rl_trading.data import ppo_holdout
from rl_trading.data.sources import fred_source
from rl_trading.experiment import ppo_refit
from rl_trading.experiment.artifacts import write_json
from rl_trading.experiment.ppo_validation import REWARD_CONDITIONS
from rl_trading.utils.paths import CONFIG_DIR, PROJECT_ROOT


def _synthetic_study(tmp_path, monkeypatch):
    before = pd.bdate_range(end="2024-12-31", periods=80)
    holdout = pd.bdate_range(start="2025-01-02", periods=30)
    symbols = ["QQQ", "SPY"]
    series = ppo_refit._MACRO_SERIES
    data = tmp_path / "sip_inputs"
    data.mkdir()
    validation = tmp_path / "ppo-dev-sip-001"
    validation.mkdir()

    market = []
    for day, date in enumerate(before.append(holdout)):
        for offset, symbol in enumerate(symbols):
            close = 100 + 5 * offset + day * (0.12 + 0.02 * offset) + np.sin(day / (3 + offset))
            if date in holdout:
                # A declining holdout exercises valid completion without an outperformance claim.
                close -= 1.2 * (day - len(before) + 1)
            market.append((date, symbol, close * 0.995, close + 1, close - 1, close, 1000 + day))
    panel = pd.DataFrame(market, columns=["timestamp", "symbol", "open", "high", "low", "close", "volume"])
    raw = {name: data / path for name, path in ppo_refit._RAW_INPUTS.items()}
    for path in raw.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    panel.loc[panel["timestamp"].isin(before)].to_csv(raw["pretest_market"], index=False)
    first = before[0].date().isoformat()
    pd.DataFrame([{"available_at": first, **dict.fromkeys(series, 3.0)}]).to_csv(raw["pretest_macro"], index=False)
    pd.DataFrame([
        {"series_id": name, "timestamp": first, "initial_release_at": first, "available_at": first, "value": 3.0}
        for name in series
    ]).to_csv(raw["pretest_macro_releases"], index=False)
    raw["pretest_calendar"].write_text(json.dumps([{"date": d.date().isoformat()} for d in before]))

    environment = load_yaml(CONFIG_DIR / "environment.yaml")
    environment["feature_columns"] = ["return_1d", "DFF"]
    ppo = load_yaml(CONFIG_DIR / "ppo.yaml")
    ppo.update(n_steps=16, batch_size=16, policy_kwargs={"net_arch": [16]})
    seeds = [7, 42, 100]
    summary = []
    for condition, seed in product(REWARD_CONDITIONS, seeds):
        path = validation / condition / f"seed_{seed}.zip"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(f"fixture validation checkpoint {condition} {seed}".encode())
        summary.append({"condition": condition, "seed": seed, **REWARD_CONDITIONS[condition],
                        "checkpoint": path.relative_to(validation).as_posix(),
                        "checkpoint_sha256": ppo_refit.sha256_file(path)})
    summary_path = validation / "validation_summary.csv"
    pd.DataFrame(summary).to_csv(summary_path, index=False)

    inputs, splits = {}, {}
    for name, dates in (("train", before[1:-20]), ("validation", before[-20:])):
        split = f"development_{name}"
        path = data / f"{split}.csv"
        panel.loc[panel["timestamp"].isin(dates)].to_csv(path, index=False)
        detail = {"sessions": len(dates), "sha256": ppo_refit.sha256_file(path)}
        start, end = dates[0].date().isoformat(), dates[-1].date().isoformat()
        splits[name] = {**detail, "first": start, "last": end}
        inputs[split] = {**detail, "file": path.name, "start": start, "end": end}
    write_json(data / "dataset_manifest.json", {
        "source": {"market_feed": "sip", "market_adjustment": "all"},
        "validation_cutoff": "2024-12-31", "symbols": symbols,
        "feature_columns": environment["feature_columns"], "benchmark_symbol": "SPY", "splits": splits,
    })
    validation_path = write_json(validation / "manifest.json", {
        "run_id": validation.name, "stage": "validation", "status": "complete", "profile": "laptop",
        "git_revision": ppo_refit._VALIDATION_REVISION, "git_worktree_dirty": False,
        "seeds": seeds, "conditions": REWARD_CONDITIONS, "completed_fits": 12, "dataset_dir": str(data),
        "config": {"environment": environment, "ppo": ppo, "symbols": symbols}, "inputs": inputs,
    })
    for name, value in {
        "_REQUESTED_STEPS": 32, "_CPU_THREADS": 1, "_PRETEST_SESSIONS": 80,
        "_TRAIN_FEATURE_SESSIONS": 59, "_VALIDATION_SESSIONS": 20,
        "_VALIDATION_START": before[-20].date().isoformat(), "_TEST_END": holdout[-1].date().isoformat(),
        "_RAW_INPUT_SHA256": {key: ppo_refit.sha256_file(path) for key, path in raw.items()},
        "_VALIDATION_SHA256": {"validation_manifest": ppo_refit.sha256_file(validation_path),
                               "validation_summary": ppo_refit.sha256_file(summary_path)},
    }.items():
        monkeypatch.setattr(ppo_refit, name, value)
    return validation, panel, holdout


def test_frozen_study_cli_orders_access_and_scores_all_histories(tmp_path, monkeypatch):
    validation, market, holdout = _synthetic_study(tmp_path, monkeypatch)
    run_id = "synthetic-final"
    results_dir = tmp_path / "results"
    run_dir = results_dir / run_id
    calls = []
    real_read = pd.read_csv

    def guarded_read(path, *args, **kwargs):
        if isinstance(path, (str, Path)) and Path(path).name in {"final_test.csv", "holdout_calendar.csv"}:
            assert (run_dir / "freeze_manifest.json").is_file()
        return real_read(path, *args, **kwargs)

    def calendar_request(url, *, headers, params):
        assert (run_dir / "freeze_manifest.json").is_file()
        calls.append("calendar")
        assert params == {"start": "2025-01-01", "end": holdout[-1].date().isoformat(), "date_type": "TRADING"}
        return [{"date": d.date().isoformat()} for d in holdout]

    def market_request(symbols, start, end, output_dir, *, feed, adjustment):
        calls.append("market")
        assert (feed, adjustment) == ("sip", "all")
        frame = market.loc[market["timestamp"].between(start, end[:10])].copy()
        output_dir.mkdir()
        frame.to_csv(output_dir / "market.csv", index=False)
        return frame

    def fred_request(url, *, params):
        calls.append("fred")
        assert params["realtime_start"] == "2025-01-01"
        assert params["observation_start"] == "2016-01-01"
        assert params["output_type"] == 4
        return {"observations": [{"realtime_start": "2025-01-02", "date": "2024-12-31", "value": "4"}]}

    monkeypatch.setattr(pd, "read_csv", guarded_read)
    monkeypatch.setattr(ppo_holdout, "get_json", calendar_request)
    monkeypatch.setattr(ppo_holdout, "fetch_market_data", market_request)
    monkeypatch.setattr(fred_source, "get_json", fred_request)
    for name in ("ALPACA_API_KEY_ID", "ALPACA_API_SECRET_KEY", "FRED_API_KEY"):
        monkeypatch.setenv(name, "synthetic")

    main = runpy.run_path(str(PROJECT_ROOT / "scripts" / "run_ppo_final.py"))["main"]
    common = ["--run-id", run_id, "--results-dir", str(results_dir)]
    evaluate = ["evaluate", *common, "--env-file", str(tmp_path / ".env")]
    with pytest.raises(SystemExit):
        main(evaluate)
    assert main(["refit", *common, "--validation-run", str(validation)]) == 0
    assert not calls
    freeze, _ = ppo_refit.load_frozen_study(run_dir)
    assert len(freeze["checkpoints"]) == 12

    scaler = run_dir / "pretest_scaler.json"
    original = scaler.read_bytes()
    scaler.write_bytes(original + b"\n")
    with pytest.raises(SystemExit, match="1"):
        main(evaluate)
    assert not calls and not (run_dir / "final_evaluation").exists()
    scaler.write_bytes(original)

    checkpoint = run_dir / freeze["checkpoints"][0]["path"]
    moved = checkpoint.with_suffix(".moved")
    checkpoint.rename(moved)
    with pytest.raises(SystemExit, match="1"):
        main(evaluate)
    assert not calls and not (run_dir / "final_evaluation").exists()
    moved.rename(checkpoint)

    # Fail once after pinning the data, then verify the retry does not call the providers.
    def interrupt(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as failed:
        failed.setitem(main.__globals__, "prepare_sip_holdout", interrupt)
        with pytest.raises(KeyboardInterrupt):
            main(evaluate)
    assert calls == ["calendar", "market", *["fred"] * 5]
    assert main([*evaluate, "--resume"]) == 0
    assert calls == ["calendar", "market", *["fred"] * 5]
    out = run_dir / "final_evaluation" / "attempt_002"
    features = pd.read_csv(out / "scored_frame.csv", parse_dates=["timestamp"])
    assert features.loc[features["timestamp"].eq(holdout[0]), "DFF"].tolist() == [0.0, 0.0]
    assert features.loc[features["timestamp"].eq(holdout[1]), "DFF"].tolist() == [1.0, 1.0]
    metric_rows = pd.read_csv(out / "metrics.csv")
    assert len(metric_rows) == 51
    paths = sorted((out / "histories").glob("*.csv"))
    assert len(paths) == 51
    for path in paths:
        history = pd.read_csv(path, parse_dates=["timestamp"])
        assert list(history["timestamp"]) == [pd.Timestamp("2024-12-31"), *holdout]
        assert history.iloc[0]["portfolio_value"] == 100_000
        assert history.iloc[0]["transaction_cost"] == 0
        assert history.iloc[1]["turnover"] > 0
        assert (history.iloc[1]["transaction_cost"] > 0) == (not path.name.startswith("zero_"))
    verdict = json.loads((out / "verdict.json").read_text())
    assert verdict["condition"] == "turnover_only" and verdict["scenario"] == "base"
    assert verdict["samples"] == 2_000 and verdict["block_size"] == 20
    assert verdict["positive_mean_total_return"] is False and verdict["supported"] is False
    assert json.loads((out / "attempt_manifest.json").read_text())["status"] == "complete"
    with pytest.raises(SystemExit):
        main(evaluate)
    assert len(calls) == 7


def test_refit_rejects_legacy_manifest_without_splits_cleanly(tmp_path, monkeypatch):
    validation, _, _ = _synthetic_study(tmp_path, monkeypatch)
    dataset = tmp_path / "sip_inputs" / "dataset_manifest.json"
    metadata = json.loads(dataset.read_text())
    del metadata["splits"]
    dataset.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="cryptographic train/validation split metadata"):
        ppo_refit._validation_inputs(validation)
