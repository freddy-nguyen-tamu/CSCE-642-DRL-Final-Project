# RL Trading

This project asks a simple question: can reinforcement learning learn a useful ETF allocation policy that holds up against normal portfolio strategies on data it has never seen?

It trains PPO, SAC, and TD3, compares them with SPY buy-and-hold, equal weight, momentum, mean variance, and risk parity, and keeps the final 2025–Aug 2026 test frozen until model selection is finished.

## Compare PPO rewards on validation data

From the repository root, install the dependencies and run the synthetic
acceptance check in Python 3.12:

```bash
python3.12 -m venv rl_trading/.venv
source rl_trading/.venv/bin/activate
python -m pip install -r rl_trading/requirements.txt
python -m pytest rl_trading/tests/test_ppo_validation.py -q
```

The test runs actual PPO on synthetic data, repeats the run with the same seed,
and checks that opening either final-stage dataset would fail the test.

For a historical development run, set the Alpaca and FRED keys using
`rl_trading/.env.example` and prepare a fresh dataset directory:

```bash
python rl_trading/scripts/prepare_ppo_validation_data.py \
  --output-dir rl_trading/data/processed/ppo-development
python rl_trading/scripts/run_ppo_validation.py \
  --run-id ppo-dev-001 --profile laptop \
  --dataset-dir rl_trading/data/processed/ppo-development
```

Preparation also pins the Alpaca trading calendar and per-split SHA-256, session
count, and date bounds required by the frozen refit checker. Previously prepared
directories lacking these records must be regenerated under a **new** directory
name; preparation never overwrites old research data.

Preparation ends at the validation cutoff, December 31, 2024. The launcher
reads only `development_train.csv` and `development_validation.csv`, and exits
after validation. Reuse the same prepared directory to repeat the study.
The four runs per seed differ only in their reward penalties
(`0` or `0.001` for each of turnover and drawdown). The laptop profile
uses seeds `7`, `42`, and `100`. Use `--profile smoke` for a short wiring
check with one seed. Smoke results do not provide research evidence.

Under `rl_trading/results/ppo_validation/<run-id>/`, `manifest.json` records
the input hashes, settings, software versions, and run status.
`validation_summary.csv` reports the selected checkpoint's net return, Sharpe,
maximum drawdown, and turnover for each condition and seed. Each pair also
has a validation curve, daily history, and PPO checkpoint. The trainer selects
checkpoints by validation Sharpe and records the requested and actual
training budgets. PPO finishes its current rollout, so the actual step count
can exceed the requested budget. Use a fresh run ID to preserve earlier results.

## Run the frozen SIP study

From the repository root, with the Python environment and the completed
`ppo-dev-sip-001` validation run available:

```bash
python rl_trading/scripts/run_ppo_final.py refit --run-id ppo-final-sip-001 \
  --validation-run rl_trading/results/ppo_validation/ppo-dev-sip-001
python rl_trading/scripts/run_ppo_final.py evaluate --run-id ppo-final-sip-001
```

**Important:** the frozen `refit` currently accepts only one pre-approved SIP
validation snapshot, pinned to exact source-file SHA-256 hashes, a Git revision,
and the `ppo-dev-sip-001` run ID inside `ppo_refit.py`. Correctly generated
development files are *not automatically approved*. Verify that the approved
snapshot and matching validation run are available; do not alter the hard-coded
hashes to silence an integrity failure. A new study requires an explicit,
reviewed freeze/acceptance step, not simply a new run ID.

`refit` fits 12 PPO checkpoints using the saved SIP and FRED snapshot through
December 2024. The latter command verifies `freeze_manifest.json`, then acquires
the January 2025–August 2026 holdout with the existing local provider credentials.
It stores the scoring inputs, daily histories, metrics, and verdict under
`rl_trading/results/ppo_final/<run-id>/final_evaluation/`. Use `evaluate --resume`
only to recover an incomplete scoring attempt after its holdout inputs were pinned.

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

Run the complete automated test suite from the repository root:

```bash
python rl_trading/run_all_tests.py
```

`run_rl.py` runs the Python correctness gate before a real experiment. The suite includes deterministic data/environment tests and tiny real Stable Baselines3 PPO/SAC/TD3 smoke runs.

Passing tests means the pipeline works. It does not mean the strategy is profitable; the frozen historical evaluation decides that.

## Sharing published replays (MongoDB Atlas + Cloudflare)

The training script always records results locally; neither researcher needs MongoDB access. Both collaborators use their **GitHub repository write access** to publish finished or interrupted JSONL histories via the existing Cloudflare Worker:

```bash
gh auth login -h github.com -s repo
python rl_trading/scripts/publish_replays_github.py --url https://YOUR_WORKER.workers.dev --all
```

The Worker verifies the signed-in GitHub account has write permission to this repository, chooses a unique namespace based on the verified GitHub login, and uses its own private MongoDB **writer** secret to upload the recorded events. Run data remains hidden until all chunks are verified; immutable runs may be uploaded repeatedly without duplication. Cloudflare uses its read-only MongoDB account to serve public replay data to guests; viewing no longer requires an access key. Researchers still require their own market-data credentials to train locally. The previous direct MongoDB publisher remains as an optional legacy tool for the project owner. See `rl_trading/visualizer/README.md` for secret setup, security constraints and Cloudflare build commands.


### Browser management (GitHub login modal)

Guests can open the public dashboard and choose any published replay without signing in. Writers click **Manage runs** to open the GitHub login modal. After authorizing GitHub, the modal permits folder/file uploads and deleting any run after typing the exact published run ID. All writes recheck GitHub repository write permission; GitHub tokens are encrypted in an HttpOnly Cloudflare session cookie and never exposed to frontend JavaScript. Large experiments should use the existing GitHub CLI publisher.

The project owner must register a repository-scoped **GitHub App** with only the `Metadata: Read-only` repository permission, install it on the selected CSCEDRL repository only, and configure `GITHUB_APP_CLIENT_ID`, `GITHUB_APP_CLIENT_SECRET`, and `AUTH_SESSION_SECRET` as Cloudflare secrets. Detailed setup instructions are in `rl_trading/visualizer/README.md`.
