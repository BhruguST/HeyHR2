"""Config loader for deterministic HR bill check (config/bill_check.yaml)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

_ROOT = Path(__file__).resolve().parents[3]
_CONFIG_PATH = _ROOT / "config" / "bill_check.yaml"


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    if not _CONFIG_PATH.exists():
        # Fallback to cwd-relative lookup if packaged differently
        alt = Path.cwd() / "config" / "bill_check.yaml"
        path = alt if alt.exists() else _CONFIG_PATH
    else:
        path = _CONFIG_PATH
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("config/bill_check.yaml must parse to a mapping")
    return data
