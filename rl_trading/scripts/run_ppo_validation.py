from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from rl_trading.experiment.ppo_validation import run_ppo_validation


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare four PPO rewards on training and validation data."
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument(
        "--results-dir", type=Path, default=PROJECT_ROOT / "results" / "ppo_validation"
    )
    parser.add_argument(
        "--profile", choices=["laptop", "research", "smoke"], default="laptop"
    )
    args = parser.parse_args()

    run_dir = run_ppo_validation(
        args.run_id,
        dataset_dir=args.dataset_dir,
        results_dir=args.results_dir,
        profile_name=args.profile,
    )
    print(f"Validation results: {run_dir}")


if __name__ == "__main__":
    main()
