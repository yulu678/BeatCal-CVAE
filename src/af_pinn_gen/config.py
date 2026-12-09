from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    return resolve_project_paths(config)


def resolve_project_paths(config: dict[str, Any]) -> dict[str, Any]:
    """Resolve known project paths without modifying the caller's dictionary."""
    config = copy.deepcopy(config)
    for key_path in (("output_dir",), ("data", "root")):
        node: Any = config
        for key in key_path[:-1]:
            if key not in node:
                node = None
                break
            node = node[key]
        if node is None or key_path[-1] not in node:
            continue
        value = Path(node[key_path[-1]])
        if not value.is_absolute():
            value = PROJECT_ROOT / value
        node[key_path[-1]] = str(value.resolve())
    return config


def _parse_value(value: str) -> Any:
    return yaml.safe_load(value)


def apply_overrides(config: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply CLI overrides such as ``loss.phase_ode=0``."""
    config = copy.deepcopy(config)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must be KEY=VALUE, got: {item}")
        dotted_key, raw_value = item.split("=", 1)
        keys = dotted_key.split(".")
        node = config
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = _parse_value(raw_value)
    return resolve_project_paths(config)

