# CSCEDRL — Final report reproduction

<!-- CSCEDRL-REPORT-REPRODUCTION -->

Reported experiment: `full_laptop_20261202_063809` (December 2, 2026).
The training source and all six experiment configuration files were verified against the report-era source dump. Matching historical Git revision: `a07f20e476d154d06c0ea28f4db7ad200047fea3`.

See [the full project README](rl_trading/README.md) for details. Run from the repository root using Python 3.12:

```bash
python3.12 -m venv rl_trading/.venv
source rl_trading/.venv/bin/activate
python -m pip install -r rl_trading/requirements.txt
cp -n rl_trading/.env.example rl_trading/.env
# Fill in your own Alpaca and FRED API credentials in rl_trading/.env.
python rl_trading/run_all_tests.py
python run_rl.py --run-id reproduce_report --profile laptop --no-visualizer
```

Use `--reuse-data` only if the original prepared data is available and passes integrity checks. The report used Alpaca IEX and the saved December 2 data snapshot. Fresh API downloads and unpinned library versions may yield different numerical results. No private credentials are required to view the [published experiment](https://csce-642-drl-final-project.qacer6973.workers.dev/).

