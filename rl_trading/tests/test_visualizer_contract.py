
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


def test_visualizer_stack_contains_requested_integration_layers() -> None:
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
        "azure-storage-blob",
        "commons-csv",
    ]:
        assert dependency in pom
    assert "/stream" in controller
    assert "/archive" in controller
    assert "/jira" in controller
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
    assert "Waiting for the first training event" in app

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

