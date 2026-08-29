from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any


RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def validate_run_id(run_id: str) -> str:
    """Reject path traversal and unstable experiment directory names."""
    value = str(run_id).strip()
    if not RUN_ID_PATTERN.fullmatch(value):
        raise ValueError(
            "run_id must contain only letters, numbers, dot, underscore, or dash"
        )
    return value


def write_json(
    path: Path,
    data: Any,
) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    output_path.write_text(
        json.dumps(
            data,
            indent=2,
            default=str,
            allow_nan=False,
        ),
        encoding="utf_8",
    )
    return output_path


def copy_shared_css(
    source: Path,
    destination: Path,
) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    shutil.copyfile(
        source,
        destination,
    )
    return destination


def snapshot_configs(
    config_dir: Path,
    destination_dir: Path,
    names: list[str],
) -> list[str]:
    """Copy exact experiment configuration files into result provenance."""
    destination_dir = Path(destination_dir)
    destination_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    copied = []
    for name in names:
        source = Path(config_dir) / name
        if not source.exists():
            raise FileNotFoundError(source)
        target = destination_dir / name
        shutil.copyfile(source, target)
        copied.append(name)

    return copied
