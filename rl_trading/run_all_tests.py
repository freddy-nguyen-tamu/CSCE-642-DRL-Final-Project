from __future__ import annotations

import compileall
import os
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET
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

REQUIRED_TEST_GROUPS = {
    "tests.test_metrics",
    "tests.test_baselines",
    "tests.test_baseline_evaluation_integration",
    "tests.test_benchmark",
    "tests.test_backtest",
    "tests.test_agent_factory",
    "tests.test_trainer",
    "tests.test_agents_smoke",
    "tests.test_action_temperature",
    "tests.test_cash_action",
    "tests.test_production_features",
    "tests.test_feature_scaling",
    "tests.test_bootstrap_statistics",
    "tests.test_walk_forward",
    "tests.test_market_source",
    "tests.test_fred_source",
    "tests.test_research_dataset",
    "tests.test_dashboard_results",
    "tests.test_experiment_protocol",
    "tests.test_outperformance_statistics",
    "tests.test_experiment_profiles",
    "tests.test_telemetry_replay",
    "tests.test_visualizer_contract",
    "tests.test_workflow_entrypoint",
}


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

        print(
            "Result: PASS"
            if passed
            else "Result: FAIL"
        )

        if not passed:
            all_passed = False

    return all_passed


def run_pytest() -> int:
    """Run every test and stream output to console and report."""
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

    runtime_environment = (
        os.environ.copy()
    )

    for variable in [
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    ]:
        runtime_environment.setdefault(
            variable,
            "1",
        )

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
        "RL smoke tests: included"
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
            env=runtime_environment,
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

        return process.wait()


def verify_required_test_groups() -> bool:
    """Verify critical evaluation and RL tests were collected."""
    if not JUNIT_REPORT.exists():
        print(
            "Required test verification failed: "
            "JUnit report does not exist"
        )
        return False

    tree = ET.parse(
        JUNIT_REPORT
    )

    classnames = {
        testcase.attrib.get(
            "classname",
            "",
        )
        for testcase in tree.iter(
            "testcase"
        )
    }

    missing = sorted(
        group
        for group in REQUIRED_TEST_GROUPS
        if group not in classnames
    )

    if missing:
        print(
            "Required test verification failed."
        )

        for group in missing:
            print(
                f"Missing test group: {group}"
            )

        return False

    print(
        "Required evaluation, baseline, and RL "
        "test groups were executed."
    )

    return True


def main() -> int:
    """Compile and run the complete CSCEDRL suite."""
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

    if (
        pytest_status == 0
        and not verify_required_test_groups()
    ):
        pytest_status = 1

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
            f"Test suite returned exit status {pytest_status}."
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
