"""Base environment shared by Stand / Walk / Fight envs."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from robo_sport.physics.robot_body import NUM_JOINTS, RobotBody
from robo_sport.physics.world import Arena
from robo_sport.utils.config import load_arena_config, load_training_config


class BaseRobotEnv(gym.Env):
    """Abstract base for single-robot environments (Stand, Walk)."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        render_mode: str | None = None,
        phase: str = "stand",
        arena_config: dict[str, Any] | None = None,
        training_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.render_mode = render_mode
        self.phase = phase

        self._orig_arena_config = arena_config
        self._orig_training_config = training_config
        self.arena_cfg = arena_config or load_arena_config()
        self.train_cfg = training_config or load_training_config()
        self.phase_cfg = self.train_cfg["phases"][phase]
        self.reward_cfg = self.phase_cfg["reward"]

        self.max_steps: int = self.phase_cfg["episode_max_steps"]

        # Action: 9 motor speeds in [-1, 1]
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(NUM_JOINTS,), dtype=np.float32
        )

        # Observation: 26D (see RobotBody.get_observation)
        obs_size = RobotBody.OBS_SIZE
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float32
        )

        self.arena: Arena | None = None
        self.robot: RobotBody | None = None
        self.step_count: int = 0
        self.renderer = None

    # ── Gym interface ─────────────────────────────────────────────

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)

        # Reload configs to guard against Box2D SWIG memory corruption
        self.arena_cfg = self._orig_arena_config or load_arena_config()
        self.train_cfg = self._orig_training_config or load_training_config()

        # Rebuild arena + robot
        if self.arena is not None:
            self.arena.destroy()

        self.arena = Arena(config=self.arena_cfg)
        self.robot = self.arena.create_robot(robot_id=0, facing_right=True)
        self.step_count = 0

        obs = self.robot.get_observation()
        return obs, {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        assert self.robot is not None and self.arena is not None
        self.step_count += 1

        self.robot.reset_step_hits()
        self.robot.apply_action(action)
        self.arena.step()

        obs = self.robot.get_observation()
        reward = self._compute_reward(action)
        terminated = self._is_terminated()
        truncated = self.step_count >= self.max_steps

        info: dict[str, Any] = {
            "step": self.step_count,
            "torso_y": self.robot.torso.position.y,
            "torso_angle": self.robot.torso.angle,
        }

        return obs, reward, terminated, truncated, info

    # ── Subclass hooks ────────────────────────────────────────────

    def _compute_reward(self, action: np.ndarray) -> float:
        raise NotImplementedError

    def _is_terminated(self) -> bool:
        raise NotImplementedError

    def render(self):
        if self.render_mode == "human":
            self._ensure_renderer()
            if self.renderer is not None:
                self.renderer.render_frame(self.arena)
        return None

    def _ensure_renderer(self):
        if self.renderer is None and self.render_mode == "human":
            try:
                from robo_sport.rendering.renderer import Renderer

                self.renderer = Renderer(config=self.arena_cfg)
            except Exception:
                pass

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        if self.arena is not None:
            self.arena.destroy()
            self.arena = None
