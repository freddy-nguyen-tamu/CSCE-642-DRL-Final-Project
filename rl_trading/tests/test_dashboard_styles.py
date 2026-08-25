from __future__ import annotations

from pathlib import Path

import pytest

from rl_trading.dashboard import app


@pytest.mark.contract
def test_dashboard_loads_shared_stylesheet() -> None:
    css = app.load_styles()

    assert "body" in css
    assert "main" in css
    assert "table" in css
    assert "button" in css


@pytest.mark.regression
def test_dashboard_does_not_embed_separate_inline_styles() -> None:
    app_source = Path(
        app.__file__
    ).read_text(
        encoding="utf_8"
    )

    assert "<style" not in app_source.lower()
