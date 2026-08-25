from __future__ import annotations

import compileall
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


def run_pytest() -> int:
    """Run all tests and preserve the pytest exit code."""
    command = [
        sys.executable,
        "-m",
        "pytest",
        "tests",
        "-q",
        "--strict-markers",
    ]

    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=False,
    )

    return completed.returncode


def main() -> int:
    """Compile project code and run the complete test suite."""
    compile_targets = [
        PROJECT_ROOT / "src",
        PROJECT_ROOT / "scripts",
        PROJECT_ROOT / "tests",
    ]

    for target in compile_targets:
        compiled = compileall.compile_dir(
            target,
            quiet=1,
        )

        if not compiled:
            print(f"Compilation failed: {target}")
            return 1

    return run_pytest()


if __name__ == "__main__":
    raise SystemExit(main())
