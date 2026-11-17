"""Verified benchmark-residual v9 launcher; rejects stale v7/v8 installation."""
from __future__ import annotations

import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parent
for path in (REPOSITORY_ROOT / "rl_trading" / "src", REPOSITORY_ROOT / "rl_trading"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def main() -> int:
    from rl_trading.experiment.strategy_contract import verify_v9_contract

    # Old PPO parameters were trained for a different action transform.
    # They cannot be interpreted as a valid v9 champion.
    if "--warm-start-from" in sys.argv[1:]:
        raise SystemExit("v9 requires fresh training: do not warm-start from v4–v8 models")
    try:
        provenance = verify_v9_contract()
    except (ImportError, TypeError, ValueError, RuntimeError, FileNotFoundError) as exc:
        raise SystemExit(f"[CSCEDRL] Strategy verification FAILED: {exc}") from exc

    print("[CSCEDRL] Strategy verified: " + provenance["strategy_id"], flush=True)
    print("[CSCEDRL] Expected source/config SHA-256 fingerprints will be saved in the experiment archive.", flush=True)
    from rl_trading.workflow import main as run_main
    return run_main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
