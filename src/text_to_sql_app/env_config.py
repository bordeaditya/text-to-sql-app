from __future__ import annotations

import os
import runpy
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EV_FILE = PROJECT_ROOT / ".ev.py"


def ev_values() -> dict[str, Any]:
    if not EV_FILE.exists():
        return {}
    return {key: value for key, value in runpy.run_path(str(EV_FILE)).items() if key.isupper()}


def config_value(values: dict[str, Any], key: str, default: str = "") -> str:
    return os.getenv(key) or str(values.get(key, default))


def config_bool(values: dict[str, Any], key: str, default: bool = False) -> bool:
    raw_default = "true" if default else "false"
    value = config_value(values, key, raw_default).strip().lower()
    return value in {"1", "true", "yes", "on"}
