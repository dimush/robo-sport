"""Tests for Arena (physics world)."""

import sys
from pathlib import Path

import pytest

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from robo_sport.physics.world import Arena


class TestArena:
    def test_creation(self):
        arena = Arena()
        assert arena.world is not None
        assert arena.ground is not None

    def test_create_single_robot(self):
        arena = Arena()
        robot = arena.create_robot(robot_id=0)
        assert robot is not None
        assert arena.robot1 is robot
        assert arena.robot2 is None

    def test_create_two_robots(self):
        arena = Arena()
        r1 = arena.create_robot(robot_id=0, facing_right=True)
        r2 = arena.create_robot(robot_id=1, facing_right=False)
        assert arena.robot1 is r1
        assert arena.robot2 is r2
        assert r1.robot_id != r2.robot_id

    def test_step(self):
        arena = Arena()
        arena.create_robot(robot_id=0)
        arena.step()

    def test_destroy_robots(self):
        arena = Arena()
        arena.create_robot(robot_id=0)
        arena.create_robot(robot_id=1)
        arena.destroy_robots()
        assert arena.robot1 is None
        assert arena.robot2 is None

    def test_multiple_steps(self):
        arena = Arena()
        arena.create_robot(robot_id=0)
        arena.create_robot(robot_id=1)
        for _ in range(100):
            arena.step()
