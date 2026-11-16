"""Contract and regression tests for compact run archives."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "archive_experiments.py"
spec = importlib.util.spec_from_file_location("archive_experiments", SCRIPT)
assert spec is not None and spec.loader is not None
archiver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archiver)


def _make_run(tmp_path: Path, name: str = "my_run") -> tuple[Path, Path]:
    project_root = tmp_path / "rl_trading"
    run = project_root / "results" / "experiments" / name
    (run / "replay").mkdir(parents=True)
    (run / "run_manifest.json").write_text('{"status":"interrupted"}', encoding="utf-8")
    (run / "replay" / "events.jsonl").write_text('{"event":"training"}\n', encoding="utf-8")
    return project_root, run


def test_archive_contains_all_run_files_and_external_models(tmp_path: Path) -> None:
    root, run = _make_run(tmp_path)
    best = root / "models" / "best" / run.name / "ppo"
    best.mkdir(parents=True)
    (best / "seed_7.zip").write_bytes(b"model data")
    checkpoints = root / "models" / "checkpoints" / run.name / "ppo"
    checkpoints.mkdir(parents=True)
    (checkpoints / "step_1.zip").write_bytes(b"checkpoint")

    destination, count, original_bytes = archiver.archive_run(
        root, run, root / "results" / "experiments"
    )

    assert count == 4
    assert original_bytes > 0
    with ZipFile(destination) as archive:
        assert sorted(archive.namelist()) == sorted([
            "results/experiments/my_run/run_manifest.json",
            "results/experiments/my_run/replay/events.jsonl",
            "models/best/my_run/ppo/seed_7.zip",
            "models/checkpoints/my_run/ppo/step_1.zip",
        ])
        assert archive.read("models/best/my_run/ppo/seed_7.zip") == b"model data"
        assert archive.testzip() is None
    assert (run / "replay" / "events.jsonl").exists()


def test_existing_archive_is_replaced_when_run_changes(tmp_path: Path) -> None:
    root, run = _make_run(tmp_path)
    output = root / "results" / "experiments"
    first, _, _ = archiver.archive_run(root, run, output)
    (run / "final").mkdir()
    (run / "final" / "summary.csv").write_text("return\n0.1\n", encoding="utf-8")

    second, _, _ = archiver.archive_run(root, run, output)
    assert first == second
    with ZipFile(second) as archive:
        assert archive.read("results/experiments/my_run/final/summary.csv") == b"return\n0.1\n"
        assert not any(name.endswith(".zip.tmp") for name in archive.namelist())


def test_refuses_output_inside_run_and_does_not_remove_sources(tmp_path: Path) -> None:
    root, run = _make_run(tmp_path)
    with pytest.raises(ValueError, match="inside a run"):
        archiver.archive_run(root, run, run / "archives")
    assert (run / "run_manifest.json").exists()


def test_refuses_symlinks_instead_of_archiving_external_data(tmp_path: Path) -> None:
    root, run = _make_run(tmp_path)
    external = tmp_path / "secret"
    external.write_text("not a run artifact", encoding="utf-8")
    try:
        (run / "linked").symlink_to(external)
    except (OSError, NotImplementedError):
        pytest.skip("Symlinks unavailable in this environment")

    with pytest.raises(ValueError, match="symlinked"):
        archiver.archive_run(root, run, root / "results" / "experiments")
    assert not (root / "results" / "experiments" / "my_run.zip").exists()


def test_multiple_runs_create_one_zip_each(tmp_path: Path) -> None:
    root, first = _make_run(tmp_path, "one")
    _, second = _make_run(tmp_path, "two")
    output = root / "results" / "experiments"

    archiver.archive_run(root, first, output)
    archiver.archive_run(root, second, output)
    archives = sorted(path.name for path in output.glob("*.zip"))
    assert archives == ["one.zip", "two.zip"]
    for name in ["one", "two"]:
        with ZipFile(output / f"{name}.zip") as archive:
            assert all(f"/{name}/" in item for item in archive.namelist())


def test_cli_packages_all_runs_from_an_unrelated_working_directory(tmp_path: Path) -> None:
    root, _ = _make_run(tmp_path, "first")
    _make_run(tmp_path, "second")
    scripts = root / "scripts"
    scripts.mkdir()
    shutil.copy2(SCRIPT, scripts / "archive_experiments.py")

    completed = subprocess.run(
        [sys.executable, str(scripts / "archive_experiments.py")],
        cwd=tmp_path, text=True, capture_output=True, check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "2/2 runs archived" in completed.stdout
    for run_id in ("first", "second"):
        with ZipFile(root / "results" / "experiments" / f"{run_id}.zip") as archive:
            assert f"results/experiments/{run_id}/run_manifest.json" in archive.namelist()
