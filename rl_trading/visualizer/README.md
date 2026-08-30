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
- Optional Microsoft Azure Blob Storage replay archival.
- Optional JIRA REST issue creation for experiment follow-up.
- JUnit/Mockito and Vitest unit tests.

All optional external integrations are disabled unless their environment variables are provided. Training never depends on Kafka, MongoDB, Azure, JIRA, or the website being available; the append-only replay JSONL file is always authoritative.
