# RL Trading

Research project for reinforcement learning portfolio allocation.

Goals

1. Build reproducible market and macro data pipelines.
2. Build a custom portfolio environment.
3. Train PPO, SAC, and TD3 agents.
4. Compare agents with conventional portfolio baselines.
5. Evaluate performance with chronological and walk forward tests.

## Testing

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the complete baseline verification suite:

```bash
python run_all_tests.py
```

Run pytest directly:

```bash
python -m pytest tests -q
```

The default suite is deterministic and offline.

It verifies configuration, market data contracts, data cleaning, chronological splitting, point in time alignment, baseline features, portfolio accounting, execution costs, slippage, reward logic, Gymnasium environment behavior, lookahead prevention, reproducibility, shared dashboard styling, imports, and the core data to environment integration flow.

PPO, SAC, TD3, live market APIs, advanced baselines, and advanced evaluation must receive their own tests when those modules are implemented.
