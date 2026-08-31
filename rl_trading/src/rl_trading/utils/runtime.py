from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any


_ENVIRONMENT_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _parse_environment_value(value: str, *, line_number: int) -> str:
    """Parse one dotenv value without evaluating shell expressions."""
    value = value.strip()
    if not value:
        return ""

    if value[0] in {"'", '"'}:
        quote = value[0]
        escaped = False
        closing_index = None
        for index in range(1, len(value)):
            character = value[index]
            if quote == '"' and character == "\\" and not escaped:
                escaped = True
                continue
            if character == quote and not escaped:
                closing_index = index
                break
            escaped = False

        if closing_index is None:
            raise ValueError(
                f"Invalid .env line {line_number}: unterminated quoted value"
            )

        remainder = value[closing_index + 1 :].strip()
        if remainder and not remainder.startswith("#"):
            raise ValueError(
                f"Invalid .env line {line_number}: unexpected text after quoted value"
            )

        parsed = value[1:closing_index]
        if quote == '"':
            parsed = (
                parsed.replace(r"\n", "\n")
                .replace(r"\r", "\r")
                .replace(r"\t", "\t")
                .replace(r'\"', '"')
                .replace(r"\\", "\\")
            )
        return parsed

    comment_match = re.search(r"\s+#", value)
    if comment_match:
        value = value[: comment_match.start()].rstrip()
    return value


def load_environment_file(
    path: str | Path,
    *,
    override: bool = False,
) -> dict[str, str]:
    """Load a dotenv-style file into ``os.environ`` without exposing secrets.

    Existing process environment variables win by default. The parser accepts
    blank lines, comments, optional ``export`` prefixes, quoted values, and
    unquoted ``KEY=value`` entries. It intentionally does not execute shell
    substitutions or commands.
    """
    environment_path = Path(path)
    if not environment_path.exists():
        return {}
    if not environment_path.is_file():
        raise ValueError(
            f"Environment path is not a file: {environment_path}"
        )

    loaded: dict[str, str] = {}
    for line_number, raw_line in enumerate(
        environment_path.read_text(encoding="utf_8_sig").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        if line.startswith("export "):
            line = line[len("export ") :].lstrip()

        if "=" not in line:
            raise ValueError(
                f"Invalid .env line {line_number}: expected KEY=VALUE"
            )

        key, raw_value = line.split("=", 1)
        key = key.strip()
        if not _ENVIRONMENT_KEY.fullmatch(key):
            raise ValueError(
                f"Invalid .env line {line_number}: invalid variable name"
            )

        value = _parse_environment_value(
            raw_value,
            line_number=line_number,
        )
        if override or key not in os.environ:
            os.environ[key] = value
            loaded[key] = value

    return loaded


def configure_training_runtime(
    config: dict[str, Any],
) -> dict[str, Any]:
    """Apply conservative CPU thread limits for laptop training."""
    requested = int(config.get("cpu_threads", 0) or 0)
    if requested < 0:
        raise ValueError("cpu_threads must be nonnegative")

    if requested > 0:
        value = str(requested)
        for name in [
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ]:
            os.environ[name] = value

    try:
        import torch

        if requested > 0:
            torch.set_num_threads(requested)
        actual_threads = int(torch.get_num_threads())
        cuda_available = bool(torch.cuda.is_available())
        device = "cuda" if cuda_available else "cpu"
    except Exception:
        actual_threads = requested or 0
        cuda_available = False
        device = "cpu"

    return {
        "requested_cpu_threads": requested,
        "torch_threads": actual_threads,
        "cuda_available": cuda_available,
        "training_device": device,
    }
