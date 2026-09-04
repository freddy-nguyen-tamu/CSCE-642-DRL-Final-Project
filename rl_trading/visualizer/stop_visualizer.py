from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
PID_FILE = HERE / "runtime" / "processes.json"


def _managed_command(name: str, pid: int) -> bool:
    cmdline = Path("/proc") / str(pid) / "cmdline"
    try:
        command = cmdline.read_bytes().replace(b"\x00", b" ").decode(
            "utf_8",
            errors="replace",
        ).lower()
    except OSError:
        return False

    if name == "backend":
        return (
            "spring-boot:run" in command
            or "training-visualizer" in command
            or "visualizerapplication" in command
        )
    if name == "frontend":
        return "vite" in command or "npm run dev" in command
    return False


def _process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _signal_group(pid: int, sig: signal.Signals) -> None:
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            os.kill(pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            pass


def _stop(name: str, pid: int) -> None:
    if not _process_alive(pid):
        print(f"{name} ({pid}) is already stopped")
        return
    if not _managed_command(name, pid):
        print(f"Skipped {name} ({pid}); PID no longer belongs to the CSCEDRL visualizer")
        return

    _signal_group(pid, signal.SIGTERM)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if not _process_alive(pid):
            print(f"Stopped {name} ({pid})")
            return
        time.sleep(0.1)

    _signal_group(pid, signal.SIGKILL)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if not _process_alive(pid):
            print(f"Stopped {name} ({pid})")
            return
        time.sleep(0.1)
    print(f"Could not confirm {name} ({pid}) stopped")


def main() -> int:
    if not PID_FILE.exists():
        print("No recorded visualizer processes.")
        return 0

    try:
        payload = json.loads(PID_FILE.read_text(encoding="utf_8"))
    except (OSError, json.JSONDecodeError):
        payload = {}

    if isinstance(payload, dict):
        for name in ("frontend", "backend"):
            raw_pid = payload.get(name)
            try:
                pid = int(raw_pid)
            except (TypeError, ValueError):
                continue
            if pid > 1:
                _stop(name, pid)

    PID_FILE.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
