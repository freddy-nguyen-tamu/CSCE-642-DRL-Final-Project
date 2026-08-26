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
