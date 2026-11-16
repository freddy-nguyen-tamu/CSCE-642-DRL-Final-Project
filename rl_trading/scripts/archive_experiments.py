"""Create one self-contained ZIP per experiment, using project-relative paths.

Run from any working directory::

    python rl_trading/scripts/archive_experiments.py

The default output is results/experiments/<run-id>.zip. Each archive contains
all files beneath results/experiments/<run-id> and any matching run-specific
models/best or models/checkpoints directory. Original files are never deleted.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _within(child: Path, parent: Path) -> bool:
    """Whether *child* resolves to *parent* or a directory inside it."""
    try:
        child.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def _collect_files(project_root: Path, run_dir: Path) -> dict[str, tuple[Path, int, int]]:
    """Snapshot all run-owned files and their sizes/mtime for change detection."""
    roots = (
        run_dir,
        project_root / "models" / "best" / run_dir.name,
        project_root / "models" / "checkpoints" / run_dir.name,
    )
    entries: dict[str, tuple[Path, int, int]] = {}

    for root in roots:
        if root.is_symlink():
            raise ValueError(f"Cannot archive symlinked source directory: {root}")
        if not root.exists():
            continue
        if not root.is_dir():
            raise ValueError(f"Expected source directory, got a file: {root}")

        for path in root.rglob("*"):
            if path.is_symlink():
                # Following symlinks could collect files outside the experiment.
                raise ValueError(f"Cannot archive symlinked file or directory: {path}")
            if not path.is_file():
                continue
            relative = path.relative_to(project_root).as_posix()
            stat = path.stat()
            entries[relative] = (path, stat.st_size, stat.st_mtime_ns)

    return dict(sorted(entries.items()))


def archive_run(project_root: Path, run_dir: Path, output_dir: Path) -> tuple[Path, int, int]:
    """Atomically package an experiment; reject runs changed while archiving."""
    project_root = project_root.resolve()
    run_dir = run_dir.resolve()
    output_dir = output_dir.resolve()

    expected_parent = project_root / "results" / "experiments"
    if run_dir.parent != expected_parent or not run_dir.is_dir():
        raise ValueError(f"Not an experiment run directory: {run_dir}")
    if _within(output_dir, run_dir):
        raise ValueError("ZIP output cannot be inside a run directory")

    entries = _collect_files(project_root, run_dir)
    if not entries:
        raise ValueError(f"Experiment contains no files: {run_dir.name}")

    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"{run_dir.name}.zip"
    # Write beside the destination so os.replace() is atomic on the same disk.
    with tempfile.NamedTemporaryFile(
        mode="wb", prefix=f".{run_dir.name}.", suffix=".zip.tmp",
        dir=output_dir, delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)

    try:
        with ZipFile(temporary_path, mode="w", compression=ZIP_DEFLATED,
                     compresslevel=6, allowZip64=True) as archive:
            for relative, (path, _, _) in entries.items():
                archive.write(path, arcname=relative)

        if _collect_files(project_root, run_dir) != entries:
            raise RuntimeError(f"Run changed during packaging: {run_dir.name}; retry later")

        with ZipFile(temporary_path, "r") as archive:
            if set(archive.namelist()) != set(entries):
                raise RuntimeError(f"ZIP file inventory mismatch: {run_dir.name}")
            damaged_entry = archive.testzip()
            if damaged_entry is not None:
                raise RuntimeError(f"ZIP integrity check failed at {damaged_entry}")

        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)

    return destination, len(entries), sum(size for _, size, _ in entries.values())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-id", action="append", dest="run_ids", metavar="NAME",
        help="Package only this run (can be repeated); default: all runs",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/experiments"),
        help="ZIP directory, relative to rl_trading (default: results/experiments)",
    )
    args = parser.parse_args(argv)

    project_root = PROJECT_ROOT
    experiments_dir = project_root / "results" / "experiments"
    if not experiments_dir.is_dir():
        parser.error(f"Experiment results directory does not exist: {experiments_dir}")

    if args.run_ids:
        if any(name in {"", ".", ".."} or Path(name).name != name
               or "/" in name or "\\" in name for name in args.run_ids):
            parser.error("Each --run-id must be a single experiment directory name")
        runs = [experiments_dir / name for name in dict.fromkeys(args.run_ids)]
        if any(not run.is_dir() or run.is_symlink() for run in runs):
            parser.error("One or more requested experiment directories do not exist")
    else:
        runs = sorted(
            (path for path in experiments_dir.iterdir()
             if path.is_dir() and not path.is_symlink()),
            key=lambda path: path.name,
        )

    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir
    if any(_within(output_dir, run) for run in runs):
        parser.error("--output-dir cannot be inside any run being archived")

    if not runs:
        print(f"No experiment runs found in {experiments_dir}")
        return 0

    failures = 0
    for run in runs:
        try:
            archive_path, file_count, original_bytes = archive_run(
                project_root, run, output_dir
            )
        except (OSError, RuntimeError, ValueError) as exc:
            failures += 1
            print(f"FAIL {run.name}: {exc}", file=sys.stderr)
            continue

        compressed_bytes = archive_path.stat().st_size
        ratio = 100 * (1 - compressed_bytes / original_bytes) if original_bytes else 0
        print(
            f"OK   {archive_path.relative_to(project_root) if _within(archive_path, project_root) else archive_path}"
            f" | {file_count} files | {compressed_bytes:,} bytes"
            f" | {ratio:.1f}% smaller"
        )

    print(f"Finished: {len(runs) - failures}/{len(runs)} runs archived")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
