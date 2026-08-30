from __future__ import annotations

import json
import os
import signal
from pathlib import Path


PID_FILE = Path(__file__).resolve().parent / "runtime" / "processes.json"


def main() -> int:
    if not PID_FILE.exists():
        print("No recorded visualizer processes.")
        return 0
    payload = json.loads(PID_FILE.read_text(encoding="utf_8"))
    for name, pid in payload.items():
        try:
            os.kill(int(pid), signal.SIGTERM)
            print(f"Stopped {name} ({pid})")
        except ProcessLookupError:
            print(f"{name} ({pid}) is already stopped")
    PID_FILE.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
