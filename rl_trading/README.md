# RL Trading

This project asks a simple question: can reinforcement learning learn a useful ETF allocation policy that holds up against normal portfolio strategies on data it has never seen?

It trains PPO, SAC, and TD3, compares them with SPY buy-and-hold, equal weight, momentum, mean variance, and risk parity, and keeps the final 2025–Aug 2026 test frozen until model selection is finished.

## Run it

From the repository root:

```bash
python run_rl.py --run-id laptop_research_2026 --profile laptop
```

Put the Alpaca and FRED credentials in `rl_trading/.env` using the names in `.env.example`. The launcher loads that file automatically, so there is no need to export the keys manually. Shell environment variables still take priority if they are set.

Use a new run id for each experiment. Add `--reuse-data` when the processed dataset already exists and passes its manifest checks.

The `laptop` profile is the practical default for my CPU-only machine: three seeds, smaller networks, a 120k-step development cap, frequent validation checks, smaller replay buffers, and conservative CPU threading. The original heavier setup is still available with `--profile research`.

## Data and research safeguards

Market data comes from Alpaca. Macro data comes from FRED initial releases rather than today's revised history, with a one-business-day availability lag. Long FRED real-time periods are downloaded in bounded chunks so the API's vintage-date limit does not break the run.

Features and scaling are causal, training/validation/test periods stay chronological, and the final test is not used for tuning. A positive result is reported only when the configured return, Sharpe, and moving-block-bootstrap checks all pass.

## Live training and replay

The workflow records training as it happens in:

```text
results/experiments/<run-id>/replay/events.jsonl
```

That log is append-only and remains the source of truth even if the visualizer is closed. After training, the same run can be replayed with play/pause, speed control, and timeline scrubbing.

When the visualizer is available, open:

```text
http://localhost:5173
```

The UI is Vue + Chart.js with a Spring Boot REST/SSE backend. The laptop profile records a frame every 250 training steps, and live delivery runs off the training thread so the visualizer cannot slow the agent. Every scalar training/validation metric gets a live trend judgment once enough observations exist: green for improving, red for worsening, and gray when the metric has no honest one-way “better” direction. Validation plateaus are recorded as warnings but no longer stop training early. Ctrl-C saves the partial replay and shuts down the Spring/Vue processes cleanly.

## Tests

`run_rl.py` runs the Python correctness gate before a real experiment. The suite includes deterministic data/environment tests and tiny real Stable Baselines3 PPO/SAC/TD3 smoke runs.

Passing tests means the pipeline works. It does not mean the strategy is profitable; the frozen historical evaluation decides that.

## Sharing published replays (MongoDB Atlas + Cloudflare)

The training script still records runs locally and does not require MongoDB. For the two-person collaboration workflow, put each person's `CSCEDRL_MONGODB_URI` writer connection string in their local, git-ignored `rl_trading/.env`, install `pymongo>=4.10,<5`, then publish finished or interrupted JSONL histories with:

```bash
python rl_trading/scripts/publish_replays_mongodb.py --owner researcher-a --all
```

Use a different `--owner` for each collaborator (e.g. `researcher-b`). The publisher verifies replay checksums, writes bounded, idempotent MongoDB documents, and publishes a run only after its chunks are verified. Cloudflare uses its own read-only MongoDB user and `REPLAY_ACCESS_KEY` Worker secret to serve saved replays. Visitors enter the shared viewing key, then explicitly select a run; no run is automatically selected on reload. See `rl_trading/visualizer/README.md` for Cloudflare connected-build commands and security notes.
