"""Tests for Gymnasium environments."""

import sys
from pathlib import Path

import numpy as np
import pytest

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from robo_sport.environment.stand_env import StandEnv
from robo_sport.environment.walk_env import WalkEnv
from robo_sport.environment.fight_env import FightEnv
from robo_sport.physics.robot_body import NUM_JOINTS, RobotBody


class TestStandEnv:
    def test_reset(self):
        env = StandEnv()
        obs, info = env.reset()
        assert obs.shape == (RobotBody.OBS_SIZE,)
        assert isinstance(info, dict)
        env.close()

    def test_step(self):
        env = StandEnv()
        obs, _ = env.reset()
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (RobotBody.OBS_SIZE,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        env.close()

    def test_action_space(self):
        env = StandEnv()
        assert env.action_space.shape == (NUM_JOINTS,)
        env.close()

    def test_multiple_steps(self):
        env = StandEnv()
        env.reset()
        for _ in range(50):
            action = env.action_space.sample()
            obs, r, term, trunc, info = env.step(action)
            if term or trunc:
                break
        env.close()


class TestWalkEnv:
    def test_reset_and_step(self):
        env = WalkEnv()
        obs, _ = env.reset()
        assert obs.shape == (RobotBody.OBS_SIZE,)
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (RobotBody.OBS_SIZE,)
        env.close()


class TestFightEnv:
    def test_reset(self):
        env = FightEnv()
        obs, info = env.reset()
        assert obs.shape == (FightEnv.OBS_SIZE,)
        env.close()

    def test_step(self):
        env = FightEnv()
        obs, _ = env.reset()
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (FightEnv.OBS_SIZE,)
        assert "agent_hp" in info
        assert "opponent_hp" in info
        env.close()

    def test_custom_opponent(self):
        def zero_opponent(obs):
            return np.zeros(NUM_JOINTS, dtype=np.float32)

        env = FightEnv(opponent_fn=zero_opponent)
        obs, _ = env.reset()
        action = np.zeros(NUM_JOINTS, dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (FightEnv.OBS_SIZE,)
        env.close()

    def test_multiple_steps(self):
        env = FightEnv()
        env.reset()
        for _ in range(100):
            action = env.action_space.sample()
            obs, r, term, trunc, info = env.step(action)
            if term or trunc:
                break
        env.close()
