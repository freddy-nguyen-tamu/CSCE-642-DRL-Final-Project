from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
BACKEND = HERE / "backend"
FRONTEND = HERE / "frontend"
RUNTIME = HERE / "runtime"
LOG_DIR = RUNTIME / "logs"
PID_FILE = RUNTIME / "processes.json"
FRONTEND_DEPENDENCY_STAMP = RUNTIME / "frontend-package.sha256"

BACKEND_HEALTH_URL = "http://127.0.0.1:8080/api/health"
BACKEND_RUNS_URL = "http://127.0.0.1:8080/api/runs"
FRONTEND_URL = "http://127.0.0.1:5173"
BACKEND_START_TIMEOUT_SECONDS = 180.0
FRONTEND_START_TIMEOUT_SECONDS = 60.0


def _say(message: str) -> None:
    print(f"[visualizer] {message}", flush=True)


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _http_ok(url: str, *, timeout: float = 0.75) -> bool:
    try:
        with urlopen(url, timeout=timeout) as response:
            return 200 <= int(response.status) < 300
    except (HTTPError, URLError, TimeoutError, OSError):
        return False


def _backend_ready() -> bool:
    # Probe both health and a real data endpoint. This catches the case where
    # Spring is listening but Hibernate/H2 is not ready to serve the UI yet.
    return _http_ok(BACKEND_HEALTH_URL) and _http_ok(BACKEND_RUNS_URL)


def _require(command: str) -> None:
    if shutil.which(command) is None:
        raise RuntimeError(f"Required command is not installed: {command}")


def _frontend_package_digest() -> str:
    package_json = FRONTEND / "package.json"
    return hashlib.sha256(package_json.read_bytes()).hexdigest()


def _frontend_install(log) -> None:
    digest = _frontend_package_digest()
    installed_digest = ""
    try:
        installed_digest = FRONTEND_DEPENDENCY_STAMP.read_text(
            encoding="utf_8"
        ).strip()
    except OSError:
        pass

    if (FRONTEND / "node_modules").exists() and installed_digest == digest:
        return

    action = (
        "Installing Vue dependencies for the first run..."
        if not (FRONTEND / "node_modules").exists()
        else "Refreshing Vue dependencies after package.json changed..."
    )
    _say(action)
    subprocess.run(
        ["npm", "install", "--no-audit", "--no-fund"],
        cwd=FRONTEND,
        stdout=log,
        stderr=subprocess.STDOUT,
        check=True,
    )
    FRONTEND_DEPENDENCY_STAMP.write_text(
        digest + "\n",
        encoding="utf_8",
    )


def _spawn(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log_path: Path,
) -> subprocess.Popen:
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


def _read_pid_payload() -> dict[str, int]:
    if not PID_FILE.is_file():
        return {}
    try:
        raw = json.loads(PID_FILE.read_text(encoding="utf_8"))
    except (OSError, json.JSONDecodeError):
        return {}

    result: dict[str, int] = {}
    if not isinstance(raw, dict):
        return result
    for name, value in raw.items():
        try:
            pid = int(value)
        except (TypeError, ValueError):
            continue
        if pid > 1:
            result[str(name)] = pid
    return result


def _looks_like_managed_process(name: str, pid: int) -> bool:
    """Avoid killing a reused PID that no longer belongs to our visualizer."""
    proc_cmdline = Path("/proc") / str(pid) / "cmdline"
    try:
        command = proc_cmdline.read_bytes().replace(b"\x00", b" ").decode(
            "utf_8",
            errors="replace",
        )
    except OSError:
        return False

    normalized = command.lower()
    if name == "backend":
        return (
            "spring-boot:run" in normalized
            or "training-visualizer" in normalized
            or "visualizerapplication" in normalized
        )
    if name == "frontend":
        return "vite" in normalized or "npm run dev" in normalized
    return False


def _terminate_previous_managed_process(name: str, pid: int) -> None:
    if not _looks_like_managed_process(name, pid):
        return

    _say(f"Restarting the existing managed {name} so the latest code is used...")
    try:
        os.killpg(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            return


def _wait_for_port_closed(port: int, *, timeout: float = 8.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _port_open(port):
            return
        time.sleep(0.2)


def _wait_until_ready(
    name: str,
    ready,
    *,
    process: subprocess.Popen | None,
    timeout: float,
    log_path: Path,
) -> None:
    deadline = time.monotonic() + timeout
    last_notice = 0.0

    while time.monotonic() < deadline:
        if ready():
            _say(f"{name} is ready.")
            return

        if process is not None:
            returncode = process.poll()
            if returncode is not None:
                raise RuntimeError(
                    f"{name} exited during startup with code {returncode}. "
                    f"See {log_path}"
                )

        elapsed = timeout - max(0.0, deadline - time.monotonic())
        if elapsed - last_notice >= 5.0:
            _say(
                f"Still starting {name} ({int(elapsed)}s). "
                f"Detailed log: {log_path}"
            )
            last_notice = elapsed
        time.sleep(0.25)

    raise RuntimeError(
        f"Timed out waiting for {name} after {int(timeout)}s. "
        f"See {log_path}"
    )


def _terminate_spawned_process(process: subprocess.Popen, *, timeout: float = 4.0) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            process.terminate()
        except (ProcessLookupError, OSError):
            return

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return
        time.sleep(0.1)

    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            process.kill()
        except (ProcessLookupError, OSError):
            pass


def _terminate_spawned_processes(processes: dict[str, subprocess.Popen]) -> None:
    for name, process in reversed(list(processes.items())):
        if process.poll() is None:
            _say(f"Stopping {name}...")
        _terminate_spawned_process(process)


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

    # A previous background visualizer can survive a stopped training run.
    # Restart only PIDs that still look like our own processes so source/config
    # changes are picked up deterministically.
    previous = _read_pid_payload()
    for name in ("frontend", "backend"):
        pid = previous.get(name)
        if pid:
            _terminate_previous_managed_process(name, pid)
    _wait_for_port_closed(5173)
    _wait_for_port_closed(8080)

    processes: dict[str, subprocess.Popen] = {}
    try:
        if _port_open(8080):
            if not _backend_ready():
                raise RuntimeError(
                    "Port 8080 is already in use by a service that is not a healthy "
                    "CSCEDRL visualizer backend."
                )
            _say("Using the existing healthy Spring backend on port 8080.")
        else:
            backend_log = LOG_DIR / "backend.log"
            _say("Starting Spring / Hibernate backend...")
            processes["backend"] = _spawn(
                ["bash", "mvnw", "-q", "spring-boot:run"],
                cwd=BACKEND,
                env=environment,
                log_path=backend_log,
            )
            _wait_until_ready(
                "Spring backend",
                _backend_ready,
                process=processes["backend"],
                timeout=BACKEND_START_TIMEOUT_SECONDS,
                log_path=backend_log,
            )

        # Start Vite only after the API is usable.
        if _port_open(5173):
            if not _http_ok(FRONTEND_URL):
                raise RuntimeError(
                    "Port 5173 is already in use but the visualizer frontend is not healthy."
                )
            _say("Using the existing healthy Vue frontend on port 5173.")
        else:
            frontend_log = LOG_DIR / "frontend.log"
            _say("Starting Vue visualizer...")
            processes["frontend"] = _spawn(
                ["npm", "run", "dev", "--", "--host", "127.0.0.1"],
                cwd=FRONTEND,
                env=environment,
                log_path=frontend_log,
            )
            _wait_until_ready(
                "Vue frontend",
                lambda: _http_ok(FRONTEND_URL),
                process=processes["frontend"],
                timeout=FRONTEND_START_TIMEOUT_SECONDS,
                log_path=frontend_log,
            )

        pid_payload = {name: process.pid for name, process in processes.items()}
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
        _say("Visualizer is ready at http://localhost:5173")
        print(json.dumps(result, indent=2), flush=True)

        if not background and processes:
            try:
                while any(process.poll() is None for process in processes.values()):
                    time.sleep(1.0)
            except KeyboardInterrupt:
                _say("Ctrl-C received; stopping visualizer processes...")
                _terminate_spawned_processes(processes)
                PID_FILE.unlink(missing_ok=True)
                raise
        return result
    except BaseException:
        _terminate_spawned_processes(processes)
        PID_FILE.unlink(missing_ok=True)
        raise

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        default=str(PROJECT_ROOT / "results" / "experiments"),
    )
    parser.add_argument("--background", action="store_true")
    args = parser.parse_args()
    try:
        start(Path(args.results_dir), background=args.background)
    except KeyboardInterrupt:
        _say("Interrupted by Ctrl-C; visualizer processes stopped.")
        return 130
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        _say(f"Startup failed: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
