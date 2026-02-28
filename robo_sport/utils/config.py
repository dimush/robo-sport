"""Configuration loader and helpers."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import yaml


_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_CONFIG_DIR = _PROJECT_ROOT / "config"

# Module-level cache to avoid re-reading YAML after Box2D SWIG may
# corrupt SafeLoader internals.
_cache: dict[str, dict[str, Any]] = {}


def load_yaml(name: str) -> dict[str, Any]:
    """Load a YAML config file from the config/ directory.

    Args:
        name: Filename (with or without .yaml extension).

    Returns:
        Parsed dictionary (deep copy from cache).
    """
    if not name.endswith(".yaml"):
        name += ".yaml"

    if name not in _cache:
        path = _CONFIG_DIR / name
        with open(path, "r", encoding="utf-8") as f:
            _cache[name] = yaml.safe_load(f)

    return copy.deepcopy(_cache[name])


def load_robot_config() -> dict[str, Any]:
    return load_yaml("robot_config")


def load_training_config() -> dict[str, Any]:
    return load_yaml("training_config")


def load_arena_config() -> dict[str, Any]:
    return load_yaml("arena_config")


def deg2rad(deg: float) -> float:
    """Convert degrees to radians."""
    return deg * math.pi / 180.0
