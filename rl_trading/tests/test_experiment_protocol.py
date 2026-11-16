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

def test_development_finished_event_does_not_duplicate_seed_keyword() -> None:
    runner_path = (
        Path(__file__).parents[1]
        / "src"
        / "rl_trading"
        / "experiment"
        / "runner.py"
    )
    text = runner_path.read_text(encoding="utf_8")
    block = text.split("finished_fields = {", 1)[1].split(
        'recorder.record(\n                    "development_run_finished"',
        1,
    )[0]

    assert '"seed": int(seed)' in block
    assert "if key not in finished_fields" in block
    assert 'seed=int(seed),\n                    timestep=int(metadata["stopped_at"]),\n                    **metadata' not in text


def test_validation_plateau_records_warning_with_optional_early_stop() -> None:
    callback_path = (
        Path(__file__).parents[1]
        / "src"
        / "rl_trading"
        / "training"
        / "callbacks.py"
    )
    text = callback_path.read_text(encoding="utf_8")
    plateau_block = text.split('"validation_plateau"', 1)[1].split("return True", 1)[0]

    assert "training_continues=not self.stop_on_plateau" in plateau_block
    assert "if self.stop_on_plateau" in plateau_block
    assert "return False" in plateau_block
    assert "plateau_ever_detected" in text
