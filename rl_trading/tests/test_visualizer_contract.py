from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PROJECT_ROOT.parent


def test_vue_visualizer_reuses_the_single_shared_stylesheet() -> None:
    frontend = PROJECT_ROOT / "visualizer" / "frontend"
    vite = (frontend / "vite.config.js").read_text(encoding="utf_8")
    main = (frontend / "src" / "main.js").read_text(encoding="utf_8")
    app = (frontend / "src" / "App.vue").read_text(encoding="utf_8")

    assert "src/rl_trading/dashboard/styles.css" in vite
    assert "@shared-styles" in main
    assert "<style" not in app.lower()


def test_visualizer_stack_preserves_local_integrations_and_removes_unused_cloud_services() -> None:
    backend = PROJECT_ROOT / "visualizer" / "backend"
    pom = (backend / "pom.xml").read_text(encoding="utf_8")
    controller = (
        backend
        / "src/main/java/edu/tamu/cscedrl/visualizer/TrainingController.java"
    ).read_text(encoding="utf_8")
    workflow = (
        REPOSITORY_ROOT / ".github" / "workflows" / "rl-ci.yml"
    ).read_text(encoding="utf_8")

    for dependency in [
        "spring-boot-starter-web",
        "spring-boot-starter-data-jpa",
        "spring-kafka",
        "mongodb-driver-sync",
        "commons-csv",
    ]:
        assert dependency in pom
    assert "/stream" in controller
    assert "/archive" not in controller
    assert "/jira" not in controller
    assert "azure-storage-blob" not in pom
    assert "AzureArchiveService" not in controller
    assert "JiraIntegrationService" not in controller
    assert "azure-delivery" not in workflow
    assert "cloudflare-api-tests" in workflow
    assert (REPOSITORY_ROOT / "cloudflare/src/worker.js").exists()
    assert (REPOSITORY_ROOT / "wrangler.jsonc").exists()
    assert "python-tests" in workflow
    assert "vue-tests" in workflow
    assert "spring-tests" in workflow


def test_visualizer_startup_waits_for_backend_before_frontend() -> None:
    visualizer = PROJECT_ROOT / "visualizer"
    startup = (visualizer / "start_visualizer.py").read_text(encoding="utf_8")
    application = (
        visualizer
        / "backend"
        / "src/main/resources/application.yml"
    ).read_text(encoding="utf_8")
    app = (
        visualizer
        / "frontend"
        / "src"
        / "App.vue"
    ).read_text(encoding="utf_8")

    assert "BACKEND_RUNS_URL" in startup
    assert "FRONTEND_DEPENDENCY_STAMP" in startup
    assert "_wait_until_ready" in startup
    assert startup.index("Starting Spring / Hibernate backend") < startup.index(
        "Starting Vue visualizer"
    )
    assert "jdbc:h2:mem:cscedrl_visualizer" in application
    assert "backendAvailable" in app
    assert "No published runs yet" in app

def test_optional_mongodb_does_not_autoconfigure_or_mix_driver_versions() -> None:
    backend = PROJECT_ROOT / "visualizer" / "backend"
    pom = (backend / "pom.xml").read_text(encoding="utf_8")
    application = (
        backend
        / "src/main/java/edu/tamu/cscedrl/visualizer/VisualizerApplication.java"
    ).read_text(encoding="utf_8")

    assert "mongodb-driver-sync" in pom
    assert "mongodb.driver.version" not in pom
    assert "MongoAutoConfiguration.class" in application


def test_frontend_tests_do_not_install_unused_jsdom() -> None:
    frontend = PROJECT_ROOT / "visualizer" / "frontend"
    package = (frontend / "package.json").read_text(encoding="utf_8")
    vite = (frontend / "vite.config.js").read_text(encoding="utf_8")

    assert '"jsdom"' not in package
    assert "environment: 'node'" in vite

def test_visualizer_makes_learning_change_and_run_history_obvious() -> None:
    project_root = Path(__file__).resolve().parents[1]
    app = (project_root / "visualizer" / "frontend" / "src" / "App.vue").read_text(
        encoding="utf_8"
    )
    replay = (
        project_root / "visualizer" / "frontend" / "src" / "replay.js"
    ).read_text(encoding="utf_8")
    scanner = (
        project_root
        / "visualizer"
        / "backend"
        / "src/main/java/edu/tamu/cscedrl/visualizer/ReplayFileScanner.java"
    ).read_text(encoding="utf_8")
    config = (project_root / "configs" / "experiment.yaml").read_text(encoding="utf_8")
    telemetry = (
        project_root / "src" / "rl_trading" / "telemetry" / "events.py"
    ).read_text(encoding="utf_8")

    assert "Improvement since this seed started" in app
    assert "Validation Sharpe improvement" in app
    assert "Reward trend improvement" in app
    # The compact toolbar replaces the legacy "saved runs" helper sentence.
    # Verify the actual run picker and replay controls remain available.
    assert "Saved experiment run" in app
    assert 'v-model="selectedRunId"' in app
    assert "run-toolbar-panel" in app
    assert "run-toolbar-playback" in app
    assert "onReplaySpace" in app
    assert "run-sidebar" in app
    assert "changeSeriesByContext" in replay
    assert "telemetry_freq: 250" in config
    assert "queue.Queue" in telemetry
    assert "RandomAccessFile" in scanner

def test_visualizer_labels_every_graph_and_recorded_metric_with_trend_state() -> None:
    project_root = Path(__file__).resolve().parents[1]
    frontend = project_root / "visualizer" / "frontend" / "src"
    app = (frontend / "App.vue").read_text(encoding="utf_8")
    chart = (frontend / "components" / "MetricChart.vue").read_text(encoding="utf_8")
    replay = (frontend / "replay.js").read_text(encoding="utf_8")
    styles = (project_root / "src" / "rl_trading" / "dashboard" / "styles.css").read_text(encoding="utf_8")

    assert "Every recorded metric trend" in app
    assert "Best eligible validation Sharpe" in app
    assert app.count(':trends="') >= 12
    assert "metricTrendRows" in replay
    assert "summarizeTrend" in replay
    assert "no fixed better direction" in replay
    assert "trend-badge" in chart
    assert "light-dark(#137333" in styles
    assert "light-dark(#b42318" in styles

