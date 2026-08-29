from __future__ import annotations

from pathlib import Path


def test_experiment_runner_freezes_selection_before_loading_test() -> None:
    runner_path = (
        Path(__file__).parents[1]
        / "src"
        / "rl_trading"
        / "experiment"
        / "runner.py"
    )
    text = runner_path.read_text(encoding="utf_8")

    selection_write = text.index(
        'run_dir / "selection_plan.json"'
    )
    final_test_read = text.index(
        '_read_dataset("final_test")'
    )

    assert selection_write < final_test_read
    assert '"test_data_used_for_selection": False' in text
