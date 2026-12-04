from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rl_trading.data.ppo_holdout import acquire_sip_holdout, prepare_sip_holdout
from rl_trading.experiment.artifacts import validate_run_id
from rl_trading.experiment.ppo_evaluation import evaluate_final_ppo
from rl_trading.experiment.ppo_refit import refit_final_ppo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the frozen SIP PPO study.")
    commands = parser.add_subparsers(dest="command", required=True)
    refit = commands.add_parser("refit", help="Train and freeze the 12 PPO checkpoints.")
    refit.add_argument("--validation-run", type=Path, required=True)
    evaluate = commands.add_parser("evaluate", help="Score one frozen run on the holdout.")
    evaluate.add_argument("--env-file", type=Path, default=ROOT / ".env")
    evaluate.add_argument("--resume", action="store_true", help="Retry with already pinned holdout data.")
    for command in (refit, evaluate):
        command.add_argument("--run-id", required=True)
        command.add_argument("--results-dir", type=Path, default=ROOT / "results" / "ppo_final")

    args = parser.parse_args(argv)
    try:
        run_dir = args.results_dir / validate_run_id(args.run_id)
        if args.command == "refit":
            result = refit_final_ppo(args.validation_run, run_dir)
        else:
            acquire = partial(acquire_sip_holdout, env_file=args.env_file)
            result = evaluate_final_ppo(run_dir, acquire, prepare_sip_holdout, resume=args.resume)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
