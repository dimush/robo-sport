"""Tests for config loading utilities."""

import sys
from pathlib import Path

import pytest

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from robo_sport.utils.config import (
    load_robot_config,
    load_training_config,
    load_arena_config,
    deg2rad,
)
import math


class TestConfig:
    def test_load_robot_config(self):
        cfg = load_robot_config()
        assert "segments" in cfg
        assert "joints" in cfg
        assert "hp" in cfg
        assert cfg["hp"] > 0

    def test_load_training_config(self):
        cfg = load_training_config()
        assert "common" in cfg
        assert "phases" in cfg
        assert "stand" in cfg["phases"]
        assert "walk" in cfg["phases"]
        assert "fight" in cfg["phases"]

    def test_load_arena_config(self):
        cfg = load_arena_config()
        assert "arena" in cfg
        assert "physics" in cfg
        assert "display" in cfg

    def test_deg2rad(self):
        assert abs(deg2rad(180) - math.pi) < 1e-6
        assert abs(deg2rad(90) - math.pi / 2) < 1e-6
        assert abs(deg2rad(0)) < 1e-6
