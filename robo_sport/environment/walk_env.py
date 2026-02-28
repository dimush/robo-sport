"""WalkEnv: Robot learns to walk forward."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from robo_sport.environment.base_env import BaseRobotEnv


class WalkEnv(BaseRobotEnv):
    """Phase 2 — learn forward locomotion.

    Reward:
        +velocity_scale × forward_velocity
        +upright_bonus proportional to cos(torso_angle)
        −energy_penalty proportional to |action|²
        −fall_penalty on termination
    """

    def __init__(self, render_mode: str | None = None, **kwargs: Any) -> None:
        super().__init__(render_mode=render_mode, phase="walk", **kwargs)

    def _compute_reward(self, action: np.ndarray) -> float:
        r = self.reward_cfg
        robot = self.robot

        reward = 0.0

        # Forward velocity reward
        vx, _ = robot.get_torso_velocity()
        reward += r["velocity_scale"] * vx  # positive = rightward

        # Upright bonus
        angle = robot.get_torso_angle()
        upright = max(0.0, math.cos(angle))
        reward += r["upright_bonus_scale"] * upright

        # Energy penalty
        energy = float(np.sum(action ** 2))
        reward -= r["energy_penalty_scale"] * energy

        # Fall
        if robot.is_fallen():
            reward += r["fall_penalty"]

        return reward

    def _is_terminated(self) -> bool:
        return self.robot.is_fallen()
