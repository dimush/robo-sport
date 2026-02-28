"""Tests for RobotBody creation and basic functionality."""

import sys
from pathlib import Path

import numpy as np
import pytest

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from Box2D import b2World
from robo_sport.physics.robot_body import RobotBody, NUM_JOINTS, JOINT_NAMES


@pytest.fixture
def world():
    w = b2World(gravity=(0, -9.81))
    yield w


@pytest.fixture
def robot(world):
    r = RobotBody(world=world, x=5.0, y=3.0, robot_id=0)
    yield r
    r.destroy()


class TestRobotBody:
    def test_creation(self, robot):
        """Robot should have 10 body segments."""
        assert len(robot.bodies) == 10

    def test_joints(self, robot):
        """Robot should have 9 named joints."""
        assert len(robot.joints) == NUM_JOINTS
        for name in JOINT_NAMES:
            assert name in robot.joints

    def test_observation_shape(self, robot):
        obs = robot.get_observation()
        assert obs.shape == (RobotBody.OBS_SIZE,)
        assert obs.dtype == np.float32

    def test_apply_action(self, robot):
        action = np.zeros(NUM_JOINTS, dtype=np.float32)
        robot.apply_action(action)
        # Should not raise

    def test_apply_action_wrong_size(self, robot):
        with pytest.raises(AssertionError):
            robot.apply_action(np.zeros(5, dtype=np.float32))

    def test_initial_hp(self, robot):
        assert robot.hp == robot.max_hp
        assert robot.hp > 0

    def test_apply_damage(self, robot):
        robot.apply_damage(30.0)
        assert robot.hp == robot.max_hp - 30.0

    def test_knockout(self, robot):
        robot.apply_damage(robot.max_hp + 10)
        assert robot.is_knocked_out()
        assert robot.hp == 0.0

    def test_not_fallen_initially(self, robot):
        # No ground contacts set
        assert not robot.is_fallen()

    def test_destroy(self, world):
        r = RobotBody(world=world, x=5.0, y=3.0, robot_id=0)
        r.destroy()
        assert len(r.bodies) == 0
        assert len(r.joints) == 0

    def test_two_robots_same_world(self, world):
        r1 = RobotBody(world=world, x=3.0, y=3.0, robot_id=0)
        r2 = RobotBody(world=world, x=7.0, y=3.0, robot_id=1)
        assert r1.robot_id != r2.robot_id
        assert len(r1.bodies) == len(r2.bodies) == 10
        r1.destroy()
        r2.destroy()
