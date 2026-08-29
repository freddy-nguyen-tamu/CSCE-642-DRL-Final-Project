from __future__ import annotations

import html
import json
import shutil
from pathlib import Path


STYLE_PATH = Path(__file__).with_name("styles.css")


def load_styles() -> str:
    """Load the single shared dashboard stylesheet."""
    return STYLE_PATH.read_text(encoding="utf_8")


def _format_percent(value: float) -> str:
    return f"{100.0 * float(value):.2f}%"


def _format_number(value, digits: int = 3) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def render_experiment_dashboard(
    run_dir: Path,
) -> Path:
    """Render a static frozen-test summary using the shared CSS system."""
    run_dir = Path(run_dir)
    dashboard_dir = run_dir / "dashboard"
    dashboard_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    shutil.copyfile(
        STYLE_PATH,
        dashboard_dir / "styles.css",
    )

    verdict = json.loads(
        (
            run_dir
            / "final"
            / "outperformance_verdict.json"
        ).read_text(encoding="utf_8")
    )

    rows = []
    for algorithm, item in sorted(verdict.items()):
        supported = bool(item["supported"])
        state = (
            "SUPPORTED"
            if supported
            else "NOT SUPPORTED"
        )
        state_class = (
            "status status-supported"
            if supported
            else "status status-not-supported"
        )
        bootstrap = item[
            "daily_excess_return_bootstrap"
        ]
        checks = item["checks"]
        check_text = ", ".join(
            f"{name}={'pass' if passed else 'fail'}"
            for name, passed in checks.items()
        )

        rows.append(
            "".join(
                [
                    "<tr>",
                    f"<td>{html.escape(algorithm.upper())}</td>",
                    f"<td><span class='{state_class}'>{state}</span></td>",
                    f"<td>{_format_percent(item['mean_rl_total_return'])}</td>",
                    f"<td>{_format_percent(item['spy_total_return'])}</td>",
                    f"<td>{_format_number(item['mean_rl_sharpe'])}</td>",
                    f"<td>{_format_number(item['spy_sharpe'])}</td>",
                    f"<td>{100.0 * float(bootstrap['ci_lower']):.4f}% to "
                    f"{100.0 * float(bootstrap['ci_upper']):.4f}%</td>",
                    f"<td>{html.escape(check_text)}</td>",
                    "</tr>",
                ]
            )
        )

    body = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>CSCEDRL Frozen Test Results</title>
  <link rel="stylesheet" href="styles.css">
</head>
<body>
  <main>
    <section class="hero">
      <p class="eyebrow">CSCEDRL research experiment</p>
      <h1>Frozen historical test</h1>
      <p>Outperformance is reported only when every configured evidence requirement passes across the multi-seed RL result.</p>
    </section>

    <section class="panel">
      <div class="section-heading">
        <h2>Outperformance verdict</h2>
        <p>Mean RL performance across seeds is compared with SPY buy-and-hold on exactly the same test dates.</p>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Algorithm</th>
              <th>Verdict</th>
              <th>RL return</th>
              <th>SPY return</th>
              <th>RL Sharpe</th>
              <th>SPY Sharpe</th>
              <th>Daily excess return 95% CI</th>
              <th>Evidence checks</th>
            </tr>
          </thead>
          <tbody>{''.join(rows)}</tbody>
        </table>
      </div>
    </section>

    <section class="chart-grid">
      <figure class="panel">
        <figcaption>Development validation curves</figcaption>
        <img src="../figures/validation_curves.png" alt="Validation Sharpe curves by algorithm and seed">
      </figure>
      <figure class="panel">
        <figcaption>Frozen-test equity curves</figcaption>
        <img src="../figures/frozen_test_equity.png" alt="Frozen historical test equity curves">
      </figure>
      <figure class="panel">
        <figcaption>Frozen-test drawdowns</figcaption>
        <img src="../figures/frozen_test_drawdown.png" alt="Frozen historical test drawdown curves">
      </figure>
    </section>
  </main>
</body>
</html>
"""

    output_path = dashboard_dir / "index.html"
    output_path.write_text(
        body,
        encoding="utf_8",
    )
    return output_path


def main() -> None:
    raise SystemExit(
        "Use render_experiment_dashboard(run_dir) from the experiment runner"
    )
