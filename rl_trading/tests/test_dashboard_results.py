from __future__ import annotations

import json

from rl_trading.dashboard.app import render_experiment_dashboard


def test_dashboard_reuses_shared_css(
    tmp_path,
) -> None:
    run_dir = tmp_path
    (run_dir / "final").mkdir()
    (run_dir / "figures").mkdir()

    payload = {
        "ppo": {
            "supported": False,
            "mean_rl_total_return": 0.10,
            "spy_total_return": 0.20,
            "mean_rl_sharpe": 0.80,
            "spy_sharpe": 1.00,
            "checks": {
                "higher_mean_total_return": False,
                "higher_mean_sharpe": False,
                "positive_excess_return_ci": False,
            },
            "daily_excess_return_bootstrap": {
                "ci_lower": -0.001,
                "ci_upper": 0.001,
            },
        }
    }
    (
        run_dir
        / "final"
        / "outperformance_verdict.json"
    ).write_text(
        json.dumps(payload),
        encoding="utf_8",
    )

    for name in [
        "validation_curves.png",
        "frozen_test_equity.png",
        "frozen_test_drawdown.png",
    ]:
        (run_dir / "figures" / name).write_bytes(b"")

    output_path = render_experiment_dashboard(
        run_dir
    )
    text = output_path.read_text(encoding="utf_8")

    assert "styles.css" in text
    assert "<style" not in text.lower()
    assert "validation_curves.png" in text
    assert "frozen_test_equity.png" in text
    assert "frozen_test_drawdown.png" in text
    assert (
        run_dir / "dashboard" / "styles.css"
    ).exists()
