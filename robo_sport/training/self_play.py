"""Self-play opponent pool for fight training."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Callable

import numpy as np

from robo_sport.physics.robot_body import NUM_JOINTS


class OpponentPool:
    """Maintains a pool of saved policies for self-play.

    Policies are saved as SB3 model .zip files.  The pool keeps track of
    paths and provides an opponent callback function that loads a random
    policy from the pool.
    """

    def __init__(
        self,
        pool_dir: str | Path = "models/opponent_pool",
        pool_size: int = 20,
        recent_bias: float = 0.8,
        num_recent: int = 5,
    ) -> None:
        self.pool_dir = Path(pool_dir)
        self.pool_dir.mkdir(parents=True, exist_ok=True)
        self.pool_size = pool_size
        self.recent_bias = recent_bias
        self.num_recent = num_recent

        # Discover existing policies
        self.policies: list[Path] = sorted(self.pool_dir.glob("*.zip"))

    def add_policy(self, model, tag: str = "") -> Path:
        """Save a copy of the current model to the pool.

        Args:
            model: A Stable-Baselines3 model with .save() method.
            tag: Optional tag for the filename.

        Returns:
            Path to the saved model.
        """
        idx = len(self.policies)
        name = f"opponent_{idx:04d}"
        if tag:
            name += f"_{tag}"
        path = self.pool_dir / name
        model.save(str(path))
        saved_path = self.pool_dir / f"{name}.zip"
        self.policies.append(saved_path)

        # Trim oldest if over capacity
        while len(self.policies) > self.pool_size:
            old = self.policies.pop(0)
            try:
                old.unlink()
            except OSError:
                pass

        return saved_path

    def sample_opponent_fn(self) -> Callable[[np.ndarray], np.ndarray]:
        """Return a callable that acts as an opponent.

        Returns a random-action function if the pool is empty, otherwise
        loads a random policy from the pool with bias towards recent ones.
        """
        if not self.policies:
            return self._random_fn

        # Bias towards recent opponents
        if (
            random.random() < self.recent_bias
            and len(self.policies) >= self.num_recent
        ):
            chosen = random.choice(self.policies[-self.num_recent :])
        else:
            chosen = random.choice(self.policies)

        return self._load_policy_fn(chosen)

    def _load_policy_fn(self, path: Path) -> Callable[[np.ndarray], np.ndarray]:
        """Load an SB3 model and return a predict function."""
        from stable_baselines3 import PPO

        try:
            model = PPO.load(str(path))
        except Exception:
            return self._random_fn

        def predict_fn(obs: np.ndarray) -> np.ndarray:
            action, _ = model.predict(obs, deterministic=True)
            return action

        return predict_fn

    @staticmethod
    def _random_fn(obs: np.ndarray) -> np.ndarray:
        return np.random.uniform(-1.0, 1.0, size=(NUM_JOINTS,)).astype(np.float32)

    def __len__(self) -> int:
        return len(self.policies)
