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
- Cloudflare Workers read-only MongoDB replay API for the publicly hosted Vue website.
- JUnit/Mockito and Vitest unit tests.

The local Java visualizer is unchanged for live training. On Cloudflare, the new native MongoDB Worker serves only saved replays: there is no public training ingest endpoint. The website requires a private replay access key, keeps it in tab memory, and asks the visitor to choose a run on each visit.

Every collaborator publishes finished or interrupted results using:

`python rl_trading/scripts/publish_replays_mongodb.py --owner researcher-a --all`

Install `pymongo>=4.10,<5` separately on each collaborator's computer and place `CSCEDRL_MONGODB_URI` (an individual Atlas writer account) in their untracked `rl_trading/.env`. Never commit MongoDB passwords.

Cloudflare secrets: `MONGODB_URI` (a *read-only* Atlas database user), `REPLAY_ACCESS_KEY` (shared viewing key). Optional `MONGODB_DATABASE=cscedrl`.

Cloudflare connected-build settings, starting at the GitHub repository root:

- Build: `npm install --no-audit --no-fund && npm --prefix rl_trading/visualizer/frontend install --no-audit --no-fund && npm --prefix rl_trading/visualizer/frontend run build`
- Deploy: `npx wrangler deploy`

The root `wrangler.jsonc` is authoritative. The fixed compatibility date is not an expiration date.

Atlas Free M0 has a 512 MB database quota. Upload only JSON telemetry and summaries, not training checkpoints or market datasets. Cloudflare Workers' direct MongoDB connection requires Atlas network access that accommodates Cloudflare's dynamic egress IPs; use least-privilege database users, strong passwords, and the website viewer key. Enabling `0.0.0.0/0` on Atlas has material network-exposure risks; if used, do so knowingly and protect database credentials. The system does not use the retired MongoDB Atlas Data API. Training continues without MongoDB or Cloudflare: append-only local JSONL is authoritative.
