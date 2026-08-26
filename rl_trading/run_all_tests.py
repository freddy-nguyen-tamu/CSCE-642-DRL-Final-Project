from __future__ import annotations

import compileall
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent

REPORT_DIR = (
    PROJECT_ROOT
    / "results"
    / "test_reports"
)

TEXT_REPORT = (
    REPORT_DIR
    / "latest_test_run.txt"
)

JUNIT_REPORT = (
    REPORT_DIR
    / "latest_junit.xml"
)


def print_header(
    title: str,
) -> None:
    """Print a readable section header."""
    print()
    print("=" * 88)
    print(title)
    print("=" * 88)


def compile_project() -> bool:
    """Compile project Python and report each target."""
    print_header(
        "PYTHON COMPILATION"
    )

    compile_targets = [
        PROJECT_ROOT / "src",
        PROJECT_ROOT / "scripts",
        PROJECT_ROOT / "tests",
    ]

    all_passed = True

    for target in compile_targets:
        print(
            f"Compiling: {target}"
        )

        passed = compileall.compile_dir(
            target,
            quiet=1,
        )

        if passed:
            print(
                "Result: PASS"
            )
        else:
            print(
                "Result: FAIL"
            )
            all_passed = False

    return all_passed


def run_pytest() -> int:
    """Run pytest and stream output to console and report."""
    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    command = [
        sys.executable,
        "-m",
        "pytest",
        "tests",
        "-vv",
        "-ra",
        "--tb=short",
        "--durations=20",
        "--strict-markers",
        f"--junitxml={JUNIT_REPORT}",
    ]

    print_header(
        "PYTEST"
    )

    print(
        "Command:"
    )

    print(
        " ".join(command)
    )

    print(
        f"Text report: {TEXT_REPORT}"
    )

    print(
        f"JUnit report: {JUNIT_REPORT}"
    )

    with TEXT_REPORT.open(
        "w",
        encoding="utf_8",
    ) as report_file:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        assert process.stdout is not None

        for line in process.stdout:
            print(
                line,
                end="",
            )

            report_file.write(
                line
            )

        return_code = process.wait()

    return return_code


def main() -> int:
    """Compile and run all CSCEDRL tests."""
    print_header(
        "CSCEDRL COMPLETE TEST SUITE"
    )

    print(
        f"Started: {datetime.now().isoformat(timespec='seconds')}"
    )

    print(
        f"Python: {sys.version.split()[0]}"
    )

    print(
        f"Platform: {platform.platform()}"
    )

    print(
        f"Project: {PROJECT_ROOT}"
    )

    if not compile_project():
        print_header(
            "FINAL RESULT"
        )

        print(
            "FAIL"
        )

        print(
            "Python compilation failed."
        )

        return 1

    pytest_status = run_pytest()

    print_header(
        "FINAL RESULT"
    )

    if pytest_status == 0:
        print(
            "PASS"
        )

        print(
            "All compilation checks and tests passed."
        )
    else:
        print(
            "FAIL"
        )

        print(
            f"Pytest returned exit status {pytest_status}."
        )

    print(
        f"Detailed text report: {TEXT_REPORT}"
    )

    print(
        f"JUnit XML report: {JUNIT_REPORT}"
    )

    return pytest_status


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
