from __future__ import annotations

from pathlib import Path


def test_repository_root_entrypoint_targets_rl_project() -> None:
    project_root = Path(__file__).resolve().parents[1]
    repository_root = project_root.parent
    entrypoint = repository_root / "run_rl.py"
    assert entrypoint.exists()
    text = entrypoint.read_text(encoding="utf_8")
    assert 'REPOSITORY_ROOT / "rl_trading"' in text
    assert "rl_trading.workflow" in text
