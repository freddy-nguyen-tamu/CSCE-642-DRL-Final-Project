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

The local Java visualizer is unchanged for live training. On Cloudflare, the Worker serves saved replays and a GitHub-authorized manual publishing endpoint; it does not expose live training ingestion. Guests can browse published replays without a login. Everyone manually chooses a run on each visit. Only contributors managing runs need GitHub write access.

Every collaborator publishes finished or interrupted runs using GitHub CLI identity (details below); they do not install PyMongo or configure Atlas accounts. The historical direct `publish_replays_mongodb.py` publisher is retained for backward compatibility.

Cloudflare secrets: `MONGODB_URI` (a *read-only* Atlas database user), `MONGODB_WRITE_URI` (Worker-only readWrite Atlas user), `GITHUB_APP_CLIENT_ID`, `GITHUB_APP_CLIENT_SECRET`, `AUTH_SESSION_SECRET` (at least 32 random characters). Optional `MONGODB_DATABASE=cscedrl`. `REPLAY_ACCESS_KEY` is retired and should be deleted from Cloudflare.

Cloudflare connected-build settings, starting at the GitHub repository root:

- Build: `npm install --no-audit --no-fund && npm --prefix rl_trading/visualizer/frontend install --no-audit --no-fund && npm --prefix rl_trading/visualizer/frontend run build`
- Deploy: `npx wrangler deploy`

The root `wrangler.jsonc` is authoritative. The fixed compatibility date is not an expiration date.

Atlas Free M0 has a 512 MB database quota. Upload only JSON telemetry and summaries, not training checkpoints or market datasets. Cloudflare Workers' direct MongoDB connection requires Atlas network access that accommodates Cloudflare's dynamic egress IPs; use least-privilege database users, strong passwords, and careful review of public replay contents. Enabling `0.0.0.0/0` on Atlas has material network-exposure risks; if used, do so knowingly and protect database credentials. The system does not use the retired MongoDB Atlas Data API. Training continues without MongoDB or Cloudflare: append-only local JSONL is authoritative.

## Publish using GitHub access only (recommended)

Researchers do **not** need MongoDB accounts, passwords, allowlist entries, or
`CSCEDRL_MONGODB_URI`. The project owner configures a fourth Atlas database
user, `cscedrl_worker_write`, with **readWrite on `cscedrl` only**. Its URI is
stored *only* as the Cloudflare Worker runtime Secret `MONGODB_WRITE_URI`.
Keep the existing `MONGODB_URI` (read-only user) secret. The legacy `REPLAY_ACCESS_KEY` is no longer used.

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


## Browser sign-in modal (project owner: one-time GitHub App setup)

The site is **public for viewing**. No MongoDB user or shared viewing key is
needed for guests. Only **upload** and **delete** require an authenticated
GitHub user with write/admin permission on the exact repository
`freddy-nguyen-tamu/CSCE-642-DRL-Final-Project`.

1. Go to `https://github.com/settings/apps/new` under **GitHub Apps** (NOT OAuth Apps).
2. Name: `CSCEDRL Research Replays` (or another available, unique name).
3. Homepage: `https://csce-642-drl-final-project.qacer6973.workers.dev/`.
4. Redirect URI: `https://csce-642-drl-final-project.qacer6973.workers.dev/api/auth/callback`.
5. Enable expiring user tokens, disable **Request user authorization during installation**,
   disable Device Flow, leave Setup URL blank and disable webhooks.
6. Permissions: repository **Metadata: Read-only** (mandatory default) and
   **No access** to every other repository, organization, account or enterprise permission.
   Subscribe to no events. Installation: **Only on this account**.
7. After creating the App, select **Install App**, choose `freddy-nguyen-tamu`,
   and choose **Only select repositories** → `CSCE-642-DRL-Final-Project`.
8. In GitHub App settings, copy the **Client ID** (NOT App ID) and create a
   **Client Secret**. The Cloudflare Worker requires these runtime secrets:

   - `GITHUB_APP_CLIENT_ID`: GitHub App client ID (usually starts with `Iv`)
   - `GITHUB_APP_CLIENT_SECRET`: GitHub App client secret
   - `AUTH_SESSION_SECRET`: independent random string of at least 32 characters;
     **rotate this when migrating** to invalidate prior OAuth App sessions

   Configure with `npx wrangler secret put NAME --name csce-642-drl-final-project`
   for each name. Confirm `/api/auth/me` shows `"enabled":true`. Delete the
   old `GITHUB_OAUTH_CLIENT_ID`, `GITHUB_OAUTH_CLIENT_SECRET` and `REPLAY_ACCESS_KEY`
   secrets from Cloudflare once the new App works. Revoke the old OAuth App
   authorization from GitHub settings.

7. Open the site as a guest and verify that the run selector works without
   signing in. Click **Manage runs** to open a centered modal, then click
   **Continue with GitHub**. GitHub hosts the authorization screen; the user
   returns to the website signed in. This cannot be completed entirely inside
   an embedded modal, because GitHub requires its own authorization redirect.
8. Select a local **experiment folder** (it must contain `replay/events.jsonl`)
   to upload via the modal. Alternatively choose replay JSONL and optional
   `run_manifest.json`, `replay_manifest.json`, `selection_plan.json`,
   `final_summary.json`, `outperformance_verdict.json` files. The browser
   uploader accepts a JSONL file up to 25 MiB; use the CLI below for larger
   experiments. The owner prefix is derived from the authenticated GitHub login.
9. To delete a run, choose it inside the modal, type its **exact published run
   ID**, and click the permanent delete control. Any current repository writer
   may delete any run. The source replay on the researcher's laptop is untouched.

The GitHub App authorization requests **no `repo` scope**. The Worker checks
`GET /repos/freddy-nguyen-tamu/CSCE-642-DRL-Final-Project/collaborators/{login}/permission`,
which GitHub documents as requiring only **Metadata: Read-only** on that repository. The Worker stores
an encrypted GitHub token in a short-lived (`8h`) `Secure`, `HttpOnly`,
`SameSite=Lax` cookie. Browser writes additionally require a matching origin
and custom action header to mitigate CSRF. The Worker always checks GitHub
permission again for each upload start or permanent deletion. CLI publishing
continues to work with `gh auth login` and an Authorization Bearer token.

Do not put GitHub client secrets, MongoDB credentials, access tokens, or session
secrets in Vue source. The separate optional GitHub CLI publisher uses the
GitHub CLI credential and may have broader grants; use the browser sign-in
modal for the narrowly scoped GitHub App flow.


### Cloudflare Workers Builds (Vue assets and branch previews)

In **Cloudflare > Workers & Pages > your Worker > Settings > Build**, select the
repository root as the Root directory, and configure:

- **Build command:** `npm run build`
- **Deploy command:** `npx wrangler deploy` (production branch only)
- **Preview command:** `npx wrangler preview` (non-production branches)

The root `npm run build` installs the separate Vue frontend dependencies and
compiles `rl_trading/visualizer/frontend/dist` before Wrangler uploads static
assets. Merely running `bun install` in the repository root does *not* install
those frontend packages or create `dist`. Workers Builds ignores the optional
`wrangler.jsonc.build` custom-build setting, so the Cloudflare dashboard Build
command must be configured explicitly. The Wrangler configuration includes
`previews: {}` for branch previews. For local deployment, `npm run deploy`
builds the Vue assets first. For local preview, use `npm run preview`.

A preview deployment is **not** a production deployment. Preview secrets and
bindings are configured separately in Cloudflare; provision only the least-
privileged read credentials that the preview actually needs.
