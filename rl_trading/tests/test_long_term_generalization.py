"""Regression checks for out-of-sample robustness and short-cycle research."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rl_trading.config.loader import load_yaml
from rl_trading.evaluation.robust_validation import (
    score_validation_windows,
    split_validation_windows,
)
from rl_trading.environments.reward import calculate_reward
from rl_trading.experiment.profiles import resolve_experiment_profile
from rl_trading.validation.sanity import sanity_check_run


def market() -> pd.DataFrame:
    timestamps = pd.bdate_range("2023-01-03", "2024-12-31")
    return pd.DataFrame({
        "timestamp": [t for t in timestamps for _ in range(2)],
        "symbol": [symbol for _ in timestamps for symbol in ("SPY", "QQQ")],
        "open": 100.0,
        "close": 100.0,
    })


@pytest.mark.evaluation
def test_disjoint_chronological_validation_windows():
    frame = market()
    windows = split_validation_windows(frame, months=6, min_bars=60)
    assert len(windows) == 4
    seen = set()
    for name, part in windows:
        assert name
        dates = set(pd.to_datetime(part["timestamp"]))
        assert len(dates) >= 60
        assert not (seen & dates)
        assert len(part) == len(dates) * 2
        seen |= dates
    assert seen == set(pd.to_datetime(frame["timestamp"]))
    assert min(seen).year == 2023
    assert max(seen).year == 2024


@pytest.mark.negative
@pytest.mark.parametrize("months", [0, -1, 0.5, True])
def test_invalid_window_width_fails(months):
    with pytest.raises(ValueError, match="validation_window_months"):
        split_validation_windows(market(), months=months)


@pytest.mark.negative
def test_short_tail_fails_instead_of_silently_dropping_dates():
    short = market().loc[lambda x: x["timestamp"] < "2023-09-01"]
    with pytest.raises(ValueError, match="need at least"):
        split_validation_windows(short, months=6, min_bars=60)


def details(sharpe, ret, dd=0.1, turnover=1.0):
    return {"sharpe_ratio": sharpe, "total_return": ret,
            "maximum_drawdown": dd, "turnover": turnover}


@pytest.mark.evaluation
def test_balanced_agent_beats_high_average_but_collapsing_policy():
    # Same mean Sharpe, but one policy loses money in a validation year.
    balanced = score_validation_windows(
        [details(1.0, .12), details(1.0, .12)], [.08, .08]
    )
    collapsing = score_validation_windows(
        [details(2.5, .50), details(-0.5, -.26)], [.08, .08]
    )
    assert balanced["validation_score"] > collapsing["validation_score"]
    assert collapsing["worst_window_return"] < 0.0
    assert balanced["mean_excess_return_vs_spy"] > 0.0


@pytest.mark.evaluation
def test_spy_benchmark_matters_for_checkpoint_selection():
    metrics = [details(1.0, .1), details(1.0, .1)]
    beats_spy = score_validation_windows(metrics, [0.02, 0.03])
    loses_spy = score_validation_windows(metrics, [0.20, 0.25])
    assert beats_spy["validation_score"] > loses_spy["validation_score"]


@pytest.mark.negative
def test_nonfinite_fold_not_promoted():
    with pytest.raises(ValueError, match="Non-finite"):
        score_validation_windows([details(1.0, .1), details(math.nan, .1)], [.05, .05])
    with pytest.raises(ValueError, match="finite SPY"):
        score_validation_windows([details(1.0, .1), details(1.0, .1)], [.05, None])


@pytest.mark.evaluation
def test_legacy_single_window_selection_remains_sharpe():
    result = score_validation_windows([details(1.25, .20)], [None])
    assert result["validation_score"] == 1.25


@pytest.mark.training
def test_quick_profile_prevents_repeated_frozen_test():
    project = Path(__file__).resolve().parents[1]
    conf = load_yaml(project / "configs" / "experiment.yaml")
    quick = resolve_experiment_profile(conf, "quick")
    laptop = resolve_experiment_profile(conf, "laptop")
    assert quick["development_only"] is True
    assert quick["agents"] == ["ppo"]
    assert quick["max_training_timesteps"] == 30000
    assert laptop.get("development_only", False) is False
    assert quick["validation_window_months"] == 6
    assert quick["validation_early_stop"] is True


@pytest.mark.training
def test_development_only_sanity_accepts_missing_frozen_artifacts(tmp_path):
    d = tmp_path / "run"
    (d / "replay").mkdir(parents=True)
    (d / "development").mkdir(parents=True)
    (d / "run_manifest.json").write_text(json.dumps({
        "run_id": "quick", "profile": "quick", "status": "development_complete",
        "test_data_loaded": False, "selection_frozen": True,
    }))
    (d / "selection_plan.json").write_text(json.dumps({
        "frozen": True, "test_data_used_for_selection": False,
    }))
    (d / "replay" / "replay_manifest.json").write_text(json.dumps({
        "replay_complete": True, "event_count": 2, "sha256": "test",
    }))
    (d / "development" / "development_summary.csv").write_text("algorithm,seed\nppo,7\n")
    result = sanity_check_run(d)
    assert result["status"] == "pass"
    assert "NOT TESTED" in result["claim"]
    assert not (d / "final").exists()


@pytest.mark.training
def test_incremental_drawdown_and_downside_reward():
    base = calculate_reward(100, 98, 0, 0.1, 0, 0.01)
    improved = calculate_reward(
        100, 98, 0, 0.1, 0, 0.01, drawdown_increase=0.02,
    )
    downside = calculate_reward(
        100, 98, 0, 0.1, 0, 0.01, drawdown_increase=0.02,
        downside_penalty=0.05,
    )
    assert improved > base
    assert downside < improved
    gain = calculate_reward(100, 102, 0, 0.0, 0, 0, downside_penalty=0.05)
    assert gain == pytest.approx(math.log(1.02))


@pytest.mark.negative
@pytest.mark.parametrize("downside,drawdown", [(-0.1, None),(0.0,-.2),(math.nan,None)])
def test_invalid_reward_configuration_fails(downside,drawdown):
    with pytest.raises(ValueError):
        calculate_reward(100, 101, 0, 0, 0, 0,
                         downside_penalty=downside, drawdown_increase=drawdown)


@pytest.mark.training
def test_risk_state_is_causal_and_keeps_legacy_state_slots():
    from rl_trading.environments.portfolio_env import PortfolioEnv

    frame = market().loc[lambda x: x["timestamp"] < "2023-03-01"].copy()
    config = {"initial_cash": 100000, "feature_columns": ["close"],
              "benchmark_symbol": "SPY", "include_risk_state": True,
              "rebalance_frequency": "weekly", "downside_penalty": 0.05,
              "drawdown_penalty_mode": "increase"}
    future = frame.copy()
    future.loc[future["timestamp"] > "2023-02-01", "close"] *= 1.4
    env1, env2 = PortfolioEnv(frame, config), PortfolioEnv(future, config)
    observation1, _ = env1.reset(seed=7)
    observation2, _ = env2.reset(seed=7)
    np.testing.assert_array_equal(observation1, observation2)
    assert env1.observation_space.shape[0] == len(env1.feature_columns)*env1.asset_count + env1.asset_count + 5
    assert np.all(observation1[-5:-3] == 0)
    assert observation1[-3] == 1  # rebalance readiness still -3
    assert observation1[-2] == 1  # 100% cash
    assert observation1[-1] == 0  # no drawdown
    action = np.zeros(env1.action_space.shape, dtype=np.float32)
    for _ in range(5):
        observation1, _, _, _, _ = env1.step(action)
        observation2, _, _, _, _ = env2.step(action)
        np.testing.assert_allclose(observation1, observation2, atol=1e-5)
    assert np.isfinite(env1._risk_state()).all()
    assert np.all((env1._risk_state() >= 0) & (env1._risk_state() <= 1))


@pytest.mark.training
def test_multiwindow_callback_selects_robust_best_checkpoint(tmp_path, monkeypatch):
    import rl_trading.training.callbacks as callbacks

    # First checkpoint has stable Sharpe; second has one spectacular fold but
    # collapses in another. The balanced checkpoint must remain champion.
    windows_by_eval = [
        [details(1.0, .15), details(1.0, .15)],
        [details(2.5, .40), details(-0.5, -.18)],
    ]
    calls = {"i": 0}

    def fake_metrics(_history):
        value = windows_by_eval[calls["i"] // 2][calls["i"] % 2]
        calls["i"] += 1
        return value

    monkeypatch.setattr(callbacks, "run_agent_backtest", lambda *a, **k: object())
    monkeypatch.setattr(callbacks, "calculate_metrics", fake_metrics)

    class FakeModel:
        def __init__(self): self.saved = []
        def save(self, path): self.saved.append(path)

    wrapper = type("Agent", (), {"model": None})()
    callback = callbacks.ValidationSharpeCallback(
        wrapper,
        [("2023", lambda: object(), .10), ("2024", lambda: object(), .10)],
        eval_freq=5, min_timesteps=5, patience_evals=3,
        min_improvement=.01, output_dir=tmp_path,
    )
    callback.model = FakeModel()
    for t in [5, 10]:
        callback.num_timesteps = t
        assert callback._on_step()
    assert callback.best_timestep == 5
    assert len(callback.model.saved) == 1
    curve = pd.read_csv(tmp_path / "validation_curve.csv")
    assert len(curve) == 2
    assert curve.iloc[0]["validation_score"] > curve.iloc[1]["validation_score"]
    assert curve.iloc[1]["worst_window_return"] < 0


@pytest.mark.integration
def test_quick_run_finishes_without_loading_final_test(tmp_path, monkeypatch):
    import rl_trading.experiment.runner as runner

    train = market().copy()
    train["timestamp"] = pd.to_datetime(train["timestamp"]) - pd.Timedelta(days=365 * 6)
    validation = market().copy()
    def read(name):
        if name == "development_train": return train
        if name == "development_validation": return validation
        raise AssertionError(f"Frozen or refit dataset opened in quick run: {name}")

    project = Path(__file__).resolve().parents[1]
    monkeypatch.setattr(runner, "_read_dataset", read)
    original_load_yaml = runner.load_yaml
    def lightweight_config(path):
        config = original_load_yaml(path)
        if Path(path).name == "environment.yaml":
            config["feature_columns"] = ["close"]
        return config
    monkeypatch.setattr(runner, "load_yaml", lightweight_config)
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(runner, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(runner, "configure_training_runtime", lambda _: {"device": "test"})
    monkeypatch.setattr(runner, "create_agent", lambda *args: object())
    calls = []

    def fake_train(agent, env, factories, seed, **kwargs):
        calls.append((seed, len(factories)))
        assert len(factories) == 4
        for _, factory, bench in factories:
            assert math.isfinite(bench)
            assert factory().timestamps[0] >= np.datetime64('2023-01-01')
        out = kwargs["output_dir"]
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"timestep": 5000, "sharpe_ratio": 1.0, "validation_score": 1.5}]).to_csv(out / "validation_curve.csv", index=False)
        return {"seed": seed, "best_validation_timestep": 5000,
                "best_validation_sharpe": 1.0, "best_validation_score": 1.5,
                "stopped_at": 5000, "stop_reason": "validation_plateau"}

    monkeypatch.setattr(runner, "train_with_validation", fake_train)
    monkeypatch.setattr(runner, "plot_validation_curves", lambda *args: None)
    result = runner.run_full_experiment("quick_run", profile_name="quick")
    assert result == {}
    assert calls == [(7, 4), (42, 4)]
    run_dir = tmp_path / "results" / "experiments" / "quick_run"
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    assert manifest["status"] == "development_complete"
    assert manifest["test_data_loaded"] is False
    assert manifest["selection_frozen"] is True
    assert sanity_check_run(run_dir)["status"] == "pass"


@pytest.mark.integration
def test_quick_warm_start_uses_prior_development_checkpoints(tmp_path, monkeypatch):
    import rl_trading.experiment.runner as runner

    train = market().copy()
    train["timestamp"] = pd.to_datetime(train["timestamp"]) - pd.Timedelta(days=365*6)
    validation = market().copy()
    def read(name):
        if name == "development_train": return train
        if name == "development_validation": return validation
        raise AssertionError(f"Invalid future data opened: {name}")

    monkeypatch.setattr(runner, "_read_dataset", read)
    original = runner.load_yaml
    monkeypatch.setattr(runner, "load_yaml", lambda path: (
        {**original(path), "feature_columns": ["close"]}
        if Path(path).name == "environment.yaml" else original(path)
    ))
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(runner, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(runner, "configure_training_runtime", lambda *_: {})
    parent = tmp_path / "results" / "experiments" / "previous"
    parent.mkdir(parents=True)
    (parent / "run_manifest.json").write_text(json.dumps({"status": "development_complete"}))
    for seed in (7, 42):
        model = parent / "development" / "ppo" / f"seed_{seed}" / "best_model.zip"
        model.parent.mkdir(parents=True)
        model.write_bytes(b"development-only checkpoint")

    loaded = []
    class FakeAgent:
        def load(self, checkpoint, environment=None):
            assert environment is not None
            loaded.append(Path(checkpoint))
            return self

    monkeypatch.setattr(runner, "create_agent", lambda *_: FakeAgent())
    def fake_train(agent, env, windows, seed, **kwargs):
        assert len(windows) == 4
        out = kwargs["output_dir"]
        out.mkdir(parents=True)
        pd.DataFrame([{"timestep": 5000, "sharpe_ratio": 1.1, "validation_score": 1.2}]).to_csv(out / "validation_curve.csv", index=False)
        return {"seed": seed, "best_validation_timestep": 5000,
                "best_validation_sharpe": 1.1, "best_validation_score": 1.2,
                "stopped_at": 5000, "stop_reason": "validation_plateau"}
    monkeypatch.setattr(runner, "train_with_validation", fake_train)
    monkeypatch.setattr(runner, "plot_validation_curves", lambda *args: None)
    runner.run_full_experiment("challenger", profile_name="quick", warm_start_run_id="previous")
    assert len(loaded) == 2
    assert all("development" in str(x) and x.parent.parent.name == "ppo" for x in loaded)
    manifest = json.loads((tmp_path / "results" / "experiments" / "challenger" / "run_manifest.json").read_text())
    assert manifest["warm_start_run_id"] == "previous"
    assert manifest["test_data_loaded"] is False


@pytest.mark.negative
def test_invalid_warm_start_source_does_not_replace_existing_runs(tmp_path, monkeypatch):
    import rl_trading.experiment.runner as runner

    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(runner, "configure_training_runtime", lambda *_: {})
    with pytest.raises(FileNotFoundError, match="Warm-start run manifest"):
        runner.run_full_experiment("future", profile_name="quick", warm_start_run_id="missing")
    assert not (tmp_path / "experiments" / "missing").exists()
