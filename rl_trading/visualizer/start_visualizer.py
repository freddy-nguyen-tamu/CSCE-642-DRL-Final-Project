from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
BACKEND = HERE / "backend"
FRONTEND = HERE / "frontend"
RUNTIME = HERE / "runtime"
LOG_DIR = RUNTIME / "logs"
PID_FILE = RUNTIME / "processes.json"


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _require(command: str) -> None:
    if shutil.which(command) is None:
        raise RuntimeError(f"Required command is not installed: {command}")


def _frontend_install(log) -> None:
    if (FRONTEND / "node_modules").exists():
        return
    subprocess.run(
        ["npm", "install", "--no-audit", "--no-fund"],
        cwd=FRONTEND,
        stdout=log,
        stderr=subprocess.STDOUT,
        check=True,
    )


def _spawn(command: list[str], *, cwd: Path, env: dict[str, str], log_path: Path) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("ab", buffering=0)
    return subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdout=handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def start(results_dir: Path, *, background: bool) -> dict[str, object]:
    _require("java")
    _require("node")
    _require("npm")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    RUNTIME.mkdir(parents=True, exist_ok=True)

    with (LOG_DIR / "frontend-install.log").open("ab", buffering=0) as install_log:
        _frontend_install(install_log)

    environment = os.environ.copy()
    environment["RL_RESULTS_DIR"] = str(Path(results_dir).resolve())

    processes: dict[str, subprocess.Popen] = {}
    if not _port_open(8080):
        processes["backend"] = _spawn(
            ["bash", "mvnw", "-q", "spring-boot:run"],
            cwd=BACKEND,
            env=environment,
            log_path=LOG_DIR / "backend.log",
        )
    if not _port_open(5173):
        processes["frontend"] = _spawn(
            ["npm", "run", "dev", "--", "--host", "127.0.0.1"],
            cwd=FRONTEND,
            env=environment,
            log_path=LOG_DIR / "frontend.log",
        )

    time.sleep(1.0)
    failed = {
        name: process.returncode
        for name, process in processes.items()
        if process.poll() is not None
    }
    if failed:
        raise RuntimeError(
            "Visualizer process failed to start; inspect visualizer/runtime/logs: "
            + json.dumps(failed)
        )

    pid_payload = {
        name: process.pid
        for name, process in processes.items()
    }
    PID_FILE.write_text(
        json.dumps(pid_payload, indent=2),
        encoding="utf_8",
    )

    result = {
        "started": True,
        "frontend": "http://localhost:5173",
        "backend": "http://localhost:8080/api/health",
        "pids": pid_payload,
        "logs": str(LOG_DIR),
    }
    print(json.dumps(result, indent=2))

    if not background and processes:
        try:
            while any(process.poll() is None for process in processes.values()):
                time.sleep(1.0)
        except KeyboardInterrupt:
            for process in processes.values():
                process.terminate()
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        default=str(PROJECT_ROOT / "results" / "experiments"),
    )
    parser.add_argument("--background", action="store_true")
    args = parser.parse_args()
    start(Path(args.results_dir), background=args.background)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
