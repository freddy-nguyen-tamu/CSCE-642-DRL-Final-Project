from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path):
    """Load configuration and reject empty files."""
    path = Path(path)

    with path.open("r", encoding="utf_8") as file:
        data = yaml.safe_load(file)

    if data is None:
        raise ValueError(f"Empty configuration: {path}")

    return data
