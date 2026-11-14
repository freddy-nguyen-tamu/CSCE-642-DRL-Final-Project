# Training Visualizer Agile / TDD Workflow

This feature is organized around auditable user stories rather than UI-only output.

## Story 1 — laptop-sized real training

As a student running CSCEDRL on a CPU-only laptop, I want the default experiment to finish in a practical amount of time while still training PPO, SAC, and TD3 across multiple seeds.

Acceptance criteria:

- `laptop` is the default experiment profile.
- The laptop profile uses three seeds, smaller neural networks, smaller replay buffers, and a 120,000-step maximum per development run.
- Validation plateaus are recorded as warnings; training continues up to its configured budget.
- A separate `research` profile preserves the larger five-seed / one-million-step experiment for stronger hardware.

## Story 2 — immutable learning replay

As a researcher, I want every meaningful learning checkpoint recorded so I can replay the complete training process after the model finishes.

Acceptance criteria:

- Training writes an append-only JSONL event stream.
- Events include algorithm, seed, phase, timestep, rewards, validation metrics, portfolio state, and available optimizer losses.
- A replay manifest records event count and SHA-256.
- A failed experiment keeps its partial replay and marks it incomplete rather than deleting evidence.

## Story 3 — live and replayable visualization

As a reviewer, I want to watch learning live and later scrub through the exact same recorded events.

Acceptance criteria:

- Vue renders reward, Sharpe, return, drawdown, portfolio value, turnover, action dispersion, and training-loss charts.
- The replay timeline supports play, pause, speed control, and arbitrary scrubbing.
- Live data is delivered from Spring REST/SSE endpoints.
- The website does not alter model training or the frozen-test protocol.
- Local Spring Boot supports live REST/SSE, while the hosted Cloudflare site offers manual selection of finished or interrupted replays without live ingestion.

## Story 4 — integration architecture

As a software-engineering reviewer, I want the visualizer to demonstrate production integration patterns without making optional infrastructure mandatory for the RL experiment.

Acceptance criteria:

- Hibernate/JPA persists indexed metadata in an H2 SQL database.
- MongoDB can mirror events as NoSQL documents when configured.
- Apache Kafka can publish events when configured.
- Each collaborator can publish recorded replay telemetry and summary manifests to shared MongoDB Atlas using an explicit local command; no cloud connection is required for training.
- Cloudflare Workers provides an access-key-protected, read-only API for the published replays. The browser requires manual run selection at each visit.
- Apache Commons CSV exports replay events.
- All optional integrations fail independently of model training.

## TDD and GitHub collaboration flow

Python tests cover profiles, replay ordering, sanity validation, and the frozen protocol. JUnit/Mockito tests cover event persistence and filesystem safety. Vitest covers replay ordering, deduplication, mistake counting, and improvement summaries.

For team use, create a GitHub issue for each story, develop on separate branches, and merge changes only after pull request review and required CI tests pass. Researchers run training on their own computers and publish results to MongoDB Atlas with distinct owner IDs. Never commit credentials, checkpoints, raw market datasets, or replay data to Git.
