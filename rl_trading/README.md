# RL Trading

Research project for reinforcement learning portfolio allocation.

Goals

1. Build reproducible market and macro data pipelines.
2. Build a custom portfolio environment.
3. Train PPO, SAC, and TD3 agents.
4. Compare agents with conventional portfolio baselines.
5. Evaluate performance with chronological and walk forward tests.

## Testing

Run the complete suite:

```bash
python run_all_tests.py
```

The runner performs Python compilation first and then executes the complete pytest suite.

The console output includes:

Individual test names and outcomes.

Failure details.

Warnings.

Slow test durations.

Results grouped by test file.

Results grouped by test category.

Session runtime.

Python and platform information.

The runner also writes:

```text
results/test_reports/latest_test_run.txt
results/test_reports/latest_junit.xml
```

A successful run returns exit code zero.

Any compilation failure, collection failure, fixture failure, test failure, or pytest error returns a nonzero exit code.

## Evaluation and RL smoke verification

The complete test suite also verifies the conventional portfolio baselines, portfolio evaluation metrics, common strategy comparison, deterministic agent backtesting, agent construction, training orchestration, and tiny real Stable Baselines3 training runs for PPO, SAC, and TD3.

Run everything with:

```bash
python run_all_tests.py
```

The PPO, SAC, and TD3 tests use tiny deterministic test only configurations so they verify model construction, training, prediction, model saving, and evaluation without performing a full financial experiment.

Passing the RL smoke tests does not mean a strategy is profitable or statistically validated. Full model evaluation must still use chronological held out data, multiple seeds, realistic transaction costs, and comparison against conventional baselines.


## Full historical RL experiment

The production experiment trains PPO, SAC, and TD3 across five seeds, selects training horizons using 2023-2024 validation only, freezes that selection, refits from scratch on all usable pretest data through 2024, and only then evaluates 2025 through August 2026 against SPY and conventional baselines.

Fast correctness gate:

```bash
python run_all_tests.py
```

Full experiment:

```bash
python scripts/run_experiment.py --run-id final_research_2026
```

A passing software suite does not imply profitability. The final result supports an outperformance claim only if the frozen historical test satisfies all configured return, Sharpe, and moving-block-bootstrap conditions.
