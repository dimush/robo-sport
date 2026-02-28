"""FightEnv: Two robots fight — single-agent wrapper with opponent from pool."""

from __future__ import annotations

import math
from typing import Any, Callable

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from robo_sport.physics.robot_body import NUM_JOINTS, RobotBody
from robo_sport.physics.world import Arena
from robo_sport.utils.config import load_arena_config, load_training_config


class FightEnv(gym.Env):
    """Phase 3 — two robots boxing.

    This wraps the fight as a single-agent env: the learning agent controls
    robot 0, while robot 1 is driven by an opponent policy callback.

    Observation (48D):
        own state (26) + opponent relative info (22):
            relative position (2), relative velocity (2),
            opponent joint angles (9), opponent joint speeds (9)

    Action (9D): motor speeds for agent's robot.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    OBS_SIZE = RobotBody.OBS_SIZE + 22  # 26 + 22 = 48

    def __init__(
        self,
        render_mode: str | None = None,
        opponent_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        arena_config: dict[str, Any] | None = None,
        training_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.render_mode = render_mode
        self.opponent_fn = opponent_fn or self._random_opponent

        self._orig_arena_config = arena_config
        self._orig_training_config = training_config
        self.arena_cfg = arena_config or load_arena_config()
        self.train_cfg = training_config or load_training_config()
        self.phase_cfg = self.train_cfg["phases"]["fight"]
        self.reward_cfg = self.phase_cfg["reward"]

        self.max_steps: int = self.phase_cfg["episode_max_steps"]

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(NUM_JOINTS,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.OBS_SIZE,), dtype=np.float32
        )

        self.arena: Arena | None = None
        self.robot: RobotBody | None = None
        self.opponent: RobotBody | None = None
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

        if self.arena is not None:
            self.arena.destroy()

        self.arena = Arena(config=self.arena_cfg)
        self.robot = self.arena.create_robot(robot_id=0, facing_right=True)
        self.opponent = self.arena.create_robot(robot_id=1, facing_right=False)
        self.step_count = 0

        obs = self._get_obs()
        return obs, {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        assert self.robot is not None and self.opponent is not None
        self.step_count += 1

        # Reset per-step hit tracking
        self.robot.reset_step_hits()
        self.opponent.reset_step_hits()

        # Apply agent action
        self.robot.apply_action(action)

        # Opponent acts from its own observation
        opp_obs = self.opponent.get_observation()
        opp_action = self.opponent_fn(opp_obs)
        self.opponent.apply_action(opp_action)

        # Physics step
        self.arena.step()

        obs = self._get_obs()
        reward = self._compute_reward(action)
        terminated = self._is_terminated()
        truncated = self.step_count >= self.max_steps

        info: dict[str, Any] = {
            "step": self.step_count,
            "agent_hp": self.robot.hp,
            "opponent_hp": self.opponent.hp,
            "hits_landed": len(self.robot.hits_landed),
            "hits_received": len(self.robot.hits_received),
        }

        return obs, reward, terminated, truncated, info

    # ── Observation ───────────────────────────────────────────────

    def _get_obs(self) -> np.ndarray:
        own = self.robot.get_observation()  # 26D

        # Relative position
        px, py = self.robot.get_torso_position()
        ox, oy = self.opponent.get_torso_position()
        rel_pos = np.array([ox - px, oy - py], dtype=np.float32)

        # Relative velocity
        vx, vy = self.robot.get_torso_velocity()
        ovx, ovy = self.opponent.get_torso_velocity()
        rel_vel = np.array([ovx - vx, ovy - vy], dtype=np.float32)

        # Opponent joint state
        opp_full = self.opponent.get_observation()
        opp_joint_angles = opp_full[6:15]   # 9D
        opp_joint_speeds = opp_full[15:24]  # 9D

        obs = np.concatenate(
            [own, rel_pos, rel_vel, opp_joint_angles, opp_joint_speeds]
        )
        return obs  # 48D

    # ── Reward ────────────────────────────────────────────────────

    def _compute_reward(self, action: np.ndarray) -> float:
        r = self.reward_cfg
        reward = 0.0

        # Hits landed
        if self.robot.hits_landed:
            reward += r["punch_landed"] * len(self.robot.hits_landed)

        # Hits received
        if self.robot.hits_received:
            reward += r["punch_received"] * len(self.robot.hits_received)

        # Knockout bonus
        if self.opponent.is_fallen() or self.opponent.is_knocked_out():
            reward += r["knockout_bonus"]

        # Knocked out penalty
        if self.robot.is_fallen() or self.robot.is_knocked_out():
            reward += r["knocked_out_penalty"]

        # Alive bonus
        reward += r["alive_bonus"]

        # Approach reward (get closer to opponent)
        px, _ = self.robot.get_torso_position()
        ox, _ = self.opponent.get_torso_position()
        distance = abs(ox - px)
        reward -= r["approach_scale"] * distance

        # Energy penalty
        energy = float(np.sum(action ** 2))
        reward -= r["energy_penalty_scale"] * energy

        return reward

    # ── Termination ───────────────────────────────────────────────

    def _is_terminated(self) -> bool:
        agent_done = self.robot.is_fallen() or self.robot.is_knocked_out()
        opp_done = self.opponent.is_fallen() or self.opponent.is_knocked_out()
        return agent_done or opp_done

    # ── Default opponent: random actions ──────────────────────────

    @staticmethod
    def _random_opponent(obs: np.ndarray) -> np.ndarray:
        return np.random.uniform(-1.0, 1.0, size=(NUM_JOINTS,)).astype(np.float32)

    # ── Rendering ─────────────────────────────────────────────────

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

    def set_opponent_fn(self, fn: Callable[[np.ndarray], np.ndarray]) -> None:
        """Replace the opponent policy (used by self-play)."""
        self.opponent_fn = fn
