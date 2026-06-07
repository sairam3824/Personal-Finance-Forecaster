from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from pff.settings import CONFIG_DIR


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


@lru_cache(maxsize=1)
def load_bank_configs() -> list[dict[str, Any]]:
    return _load_yaml(CONFIG_DIR / "banks.yaml").get("banks", [])


@lru_cache(maxsize=1)
def load_category_rules() -> dict[str, list[str]]:
    return _load_yaml(CONFIG_DIR / "categories.yaml").get("categories", {})

