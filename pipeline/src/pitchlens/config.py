"""Load the YAML config and resolve paths against the repository root."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a config from `<root>/configs/` and make its directories absolute."""
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = path.parent.parent
    for key in ("data_dir", "runs_dir"):
        cfg[key] = root / cfg[key]
    return cfg
