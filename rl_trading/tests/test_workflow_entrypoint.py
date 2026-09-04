from __future__ import annotations

import os
from pathlib import Path

from rl_trading.utils.runtime import load_environment_file


def test_repository_root_entrypoint_targets_rl_project() -> None:
    project_root = Path(__file__).resolve().parents[1]
    repository_root = project_root.parent
    entrypoint = repository_root / "run_rl.py"
    assert entrypoint.exists()
    text = entrypoint.read_text(encoding="utf_8")
    assert 'REPOSITORY_ROOT / "rl_trading"' in text
    assert "rl_trading.workflow" in text


def test_workflow_loads_project_dotenv_before_credentials() -> None:
    project_root = Path(__file__).resolve().parents[1]
    workflow = project_root / "src" / "rl_trading" / "workflow.py"
    text = workflow.read_text(encoding="utf_8")
    assert 'PROJECT_ROOT / ".env"' in text
    assert "_load_project_environment()" in text


def test_environment_file_loads_values_and_preserves_exports(
    tmp_path: Path,
    monkeypatch,
) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "\n".join(
            [
                "# local secrets",
                "ALPACA_API_KEY_ID=from-file",
                'ALPACA_API_SECRET_KEY="quoted secret"',
                "export FRED_API_KEY=fred-file # comment",
                "ALPACA_DATA_FEED=iex",
            ]
        )
        + "\n",
        encoding="utf_8",
    )

    names = [
        "ALPACA_API_KEY_ID",
        "ALPACA_API_SECRET_KEY",
        "FRED_API_KEY",
        "ALPACA_DATA_FEED",
    ]
    for name in names:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ALPACA_API_KEY_ID", "already-exported")

    loaded = load_environment_file(dotenv)

    assert os.environ["ALPACA_API_KEY_ID"] == "already-exported"
    assert os.environ["ALPACA_API_SECRET_KEY"] == "quoted secret"
    assert os.environ["FRED_API_KEY"] == "fred-file"
    assert os.environ["ALPACA_DATA_FEED"] == "iex"
    assert "ALPACA_API_KEY_ID" not in loaded
    assert set(loaded) == {
        "ALPACA_API_SECRET_KEY",
        "FRED_API_KEY",
        "ALPACA_DATA_FEED",
    }

def test_existing_run_is_rejected_before_expensive_work() -> None:
    project_root = Path(__file__).resolve().parents[1]
    workflow = project_root / "src" / "rl_trading" / "workflow.py"
    text = workflow.read_text(encoding="utf_8")
    body = text.split("def run_workflow(", 1)[1]

    assert "run_id = _ensure_new_run_id(run_id)" in body
    assert body.index("run_id = _ensure_new_run_id(run_id)") < body.index("run_test_gate()")
    assert body.index("run_id = _ensure_new_run_id(run_id)") < body.index("_start_visualizer()")
    assert body.index("run_id = _ensure_new_run_id(run_id)") < body.index("prepare_data(feed=feed)")
    assert "except FileExistsError as exc" in text

def test_ctrl_c_finalizes_partial_run_and_stops_visualizer() -> None:
    project_root = Path(__file__).resolve().parents[1]
    workflow = (project_root / "src" / "rl_trading" / "workflow.py").read_text(encoding="utf_8")
    runner = (project_root / "src" / "rl_trading" / "experiment" / "runner.py").read_text(encoding="utf_8")
    stopper = (project_root / "visualizer" / "stop_visualizer.py").read_text(encoding="utf_8")
    starter = (project_root / "visualizer" / "start_visualizer.py").read_text(encoding="utf_8")

    assert "except KeyboardInterrupt" in workflow
    assert "_stop_visualizer()" in workflow
    assert "return 130" in workflow
    assert '"run_interrupted"' in runner
    assert '"status": "interrupted"' in runner
    assert "os.killpg" in stopper
    assert "SIGKILL" in stopper
    assert "_terminate_spawned_processes(processes)" in starter

