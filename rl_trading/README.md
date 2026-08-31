# RL Trading

Research project for reinforcement-learning portfolio allocation using PPO, SAC, and TD3 against chronological historical ETF data and conventional baselines.

## One-command real experiment

Run from the repository root (`/home/projects/CSCEDRL`). The root entrypoint automatically finds `rl_trading`, runs the Python correctness suite, downloads and sanity-checks Alpaca/FRED data, builds leakage-safe research splits, starts the live visualizer when Java/Node dependencies are available, trains the CPU-friendly laptop profile, freezes validation-based selection, refits, evaluates the unseen historical test, records a replay, and performs final sanity checks.

Store local data credentials in `rl_trading/.env` using the names from `.env.example`. The launcher automatically loads that file before data access; values already exported in the shell take precedence and are never overwritten. The `.env` file is Git-ignored and must not be committed.

```bash
python run_rl.py --run-id laptop_research_2026 --profile laptop
```

Use a new run id for every frozen experiment. If the processed dataset is already present and has passed the saved manifest checks, add `--reuse-data`. Pass `--feed iex` or `--feed sip` only when you want to override `ALPACA_DATA_FEED` from `.env`. The larger five-seed / one-million-step configuration remains available as `--profile research` for stronger hardware.

## Laptop profile

The default laptop profile keeps all three algorithms but reduces the compute burden to three seeds, a 120,000-step maximum development budget, earlier validation-based plateau stopping, 64×64 networks, smaller SAC/TD3 replay buffers, fewer off-policy gradient updates, and explicit CPU thread limits. This still performs real reinforcement-learning updates; it is not the tiny smoke configuration used by tests.

## Recorded learning and replay

Every experiment writes an append-only event stream to:

```text
results/experiments/<run-id>/replay/events.jsonl
```

The stream records training checkpoints, rewards, validation Sharpe/return/drawdown, portfolio state, action statistics, available optimizer losses, selection freeze, final test results, baselines, and the final evidence verdict. A replay manifest stores the event count and SHA-256 so the training history can be replayed after training finishes.

When the visualizer starts successfully, open:

```text
http://localhost:5173
```

The Vue interface supports live updates plus play/pause, speed control, and timeline scrubbing over completed replays.

## Visualizer engineering stack

The visualizer deliberately keeps optional enterprise integrations out of the training critical path:

- Vue 3 and Chart.js for the browser UI.
- Java and Spring Boot for REST/SSE APIs.
- Hibernate / Spring Data JPA with H2 SQL for indexed run metadata.
- Optional MongoDB event mirroring for NoSQL storage.
- Optional Apache Kafka event publishing.
- Apache Commons CSV export.
- Optional Microsoft Azure Blob Storage replay archival.
- Optional JIRA REST issue creation.
- JUnit/Mockito, Vitest, and the existing pytest suite for TDD-oriented coverage.
- GitHub Actions for Python, Vue, and Spring CI plus optional Azure delivery.

Training remains valid when Kafka, MongoDB, Azure, JIRA, or the visualizer are unavailable because the local JSONL replay is authoritative.

## Testing

The Python gate compiles `src`, `scripts`, and tests, then runs the full deterministic pytest suite including real tiny Stable Baselines3 PPO/SAC/TD3 smoke training. It writes detailed text and JUnit reports under `results/test_reports/`.

Passing smoke tests proves that the software path works; it does not prove profitability. The final historical outperformance claim is supported only if the frozen test satisfies every configured return, Sharpe, and moving-block-bootstrap condition.
