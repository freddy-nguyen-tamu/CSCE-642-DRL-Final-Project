from __future__ import annotations

import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = REPOSITORY_ROOT / "rl_trading"
SRC_ROOT = PROJECT_ROOT / "src"

for path in [SRC_ROOT, PROJECT_ROOT]:
    value = str(path)
    if value not in sys.path:
        sys.path.insert(0, value)

from rl_trading.workflow import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
