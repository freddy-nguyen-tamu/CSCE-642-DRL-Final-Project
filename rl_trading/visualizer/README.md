# CSCEDRL Live Training Visualizer

The visualizer is a replayable companion to the Python reinforcement-learning experiment.
The Python trainer remains the source of truth and appends events to
`results/experiments/<run-id>/replay/events.jsonl`. The website reads the same event stream live and can replay it after training finishes.

Architecture:

- Vue 3 + Chart.js frontend for live charts and replay controls.
- Java/Spring Boot REST and SSE backend.
- Spring Data JPA/Hibernate with H2 SQL for indexed run/event metadata.
- Optional MongoDB document mirroring for NoSQL event storage.
- Optional Apache Kafka publishing for training-event integration.
- Apache Commons CSV export endpoint.
- MongoDB Atlas Free shared experiment archives (published manually from a collaborator laptop).
- Cloudflare Workers read-only replay API and GitHub-authenticated upload gateway for the publicly hosted Vue website.
- JUnit/Mockito and Vitest unit tests.

The local Java visualizer is unchanged for live training. On Cloudflare, the Worker serves saved replays and a GitHub-authorized manual publishing endpoint; it does not expose live training ingestion. The website requires a private replay access key, keeps it in tab memory, and asks the visitor to choose a run on each visit.

Every collaborator publishes finished or interrupted runs using GitHub CLI identity (details below); they do not install PyMongo or configure Atlas accounts. The historical direct `publish_replays_mongodb.py` publisher is retained for backward compatibility.

Cloudflare secrets: `MONGODB_URI` (a *read-only* Atlas database user), `MONGODB_WRITE_URI` (Worker-only readWrite Atlas user), `REPLAY_ACCESS_KEY` (shared viewing key). Optional `MONGODB_DATABASE=cscedrl`.

Cloudflare connected-build settings, starting at the GitHub repository root:

- Build: `npm install --no-audit --no-fund && npm --prefix rl_trading/visualizer/frontend install --no-audit --no-fund && npm --prefix rl_trading/visualizer/frontend run build`
- Deploy: `npx wrangler deploy`

The root `wrangler.jsonc` is authoritative. The fixed compatibility date is not an expiration date.

Atlas Free M0 has a 512 MB database quota. Upload only JSON telemetry and summaries, not training checkpoints or market datasets. Cloudflare Workers' direct MongoDB connection requires Atlas network access that accommodates Cloudflare's dynamic egress IPs; use least-privilege database users, strong passwords, and the website viewer key. Enabling `0.0.0.0/0` on Atlas has material network-exposure risks; if used, do so knowingly and protect database credentials. The system does not use the retired MongoDB Atlas Data API. Training continues without MongoDB or Cloudflare: append-only local JSONL is authoritative.

## Publish using GitHub access only (recommended)

Researchers do **not** need MongoDB accounts, passwords, allowlist entries, or
`CSCEDRL_MONGODB_URI`. The project owner configures a fourth Atlas database
user, `cscedrl_worker_write`, with **readWrite on `cscedrl` only**. Its URI is
stored *only* as the Cloudflare Worker runtime Secret `MONGODB_WRITE_URI`.
Keep the existing `MONGODB_URI` (read-only user) and `REPLAY_ACCESS_KEY` secrets.

Each researcher needs **write permission** on the GitHub repository
`freddy-nguyen-tamu/CSCE-642-DRL-Final-Project`, plus GitHub CLI authenticated
with that account (`gh auth login -h github.com -s repo`). To upload a run:

```bash
python rl_trading/scripts/publish_replays_github.py --url https://YOUR_WORKER.workers.dev --run-id my-run
```

Or `--all` to publish all local runs. The CLI obtains the user's GitHub token
from `gh auth token`, uses it for one GitHub repository permission check through
the Cloudflare Worker, then uploads events using a temporary, run-scoped token.
The Worker derives the `owner` from the verified GitHub account, so researchers
cannot claim another collaborator's identity. Runs are immutable once published.
This is a **manual publish after local training**, not live streaming.

Only replay metrics and JSON artifacts go into Atlas; checkpoints, full replay
buffers and market data remain local. Training needs Alpaca/FRED credentials
but *never* MongoDB credentials. The legacy `publish_replays_mongodb.py`
remains available for the owner's existing direct publishing, but is not needed
by collaborators. Revoke the original per-researcher Atlas database accounts
once the GitHub-only workflow has been verified if direct database access is
no longer desired.

GitHub CLI authentication may save its credential in a local file when no OS
credential manager is available. Do not expose GitHub tokens in logs, Git
commits, URLs or chat. The Worker accepts uploads from users with GitHub write
access to the repository; review collaborator permissions when revoking access.
