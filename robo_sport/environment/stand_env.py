"""StandEnv: Robot learns to stand upright under gravity."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from robo_sport.environment.base_env import BaseRobotEnv


class StandEnv(BaseRobotEnv):
    """Phase 1 — learn to maintain an upright posture.

    Reward:
        +alive_bonus each step (for not falling)
        +upright_bonus proportional to cos(torso_angle)
        −energy_penalty proportional to |action|²
        −fall_penalty on termination (head/torso on ground)
    """

    def __init__(self, render_mode: str | None = None, **kwargs: Any) -> None:
        super().__init__(render_mode=render_mode, phase="stand", **kwargs)

    def _compute_reward(self, action: np.ndarray) -> float:
        r = self.reward_cfg
        robot = self.robot

        # Alive bonus
        reward = r["alive_bonus"]

        # Upright bonus: 1.0 when perfectly vertical, 0 when horizontal
        angle = robot.get_torso_angle()
        upright = max(0.0, math.cos(angle))
        reward += r["upright_bonus_scale"] * upright

        # Energy penalty
        energy = float(np.sum(action ** 2))
        reward -= r["energy_penalty_scale"] * energy

        # Height bonus — encourage staying at original height
        _, y = robot.get_torso_position()
        # Nominal standing height is ~2.0m (spawn y)
        height_bonus = max(0.0, min(1.0, y / 2.0))
        reward += 0.2 * height_bonus

        # Fall penalty is applied when terminated
        if robot.is_fallen():
            reward += r["fall_penalty"]

        return reward

    def _is_terminated(self) -> bool:
        return self.robot.is_fallen()
