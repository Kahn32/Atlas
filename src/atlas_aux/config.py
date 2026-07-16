from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open() as stream:
        config = yaml.safe_load(stream)
    required = {"seed", "data", "model", "training", "evaluation"}
    missing = required - config.keys()
    if missing:
        raise ValueError(f"Config is missing sections: {sorted(missing)}")
    return config

