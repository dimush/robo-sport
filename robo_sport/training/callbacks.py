"""Stable-Baselines3 callbacks for training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from stable_baselines3.common.callbacks import BaseCallback


class CurriculumCallback(BaseCallback):
    """Monitors training progress and triggers phase transitions.

    Logs average episode reward and checks if it exceeds the threshold
    for advancing to the next training phase.
    """

    def __init__(
        self,
        phase: str,
        success_threshold: float = 0.0,
        check_freq: int = 10000,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose)
        self.phase = phase
        self.success_threshold = success_threshold
        self.check_freq = check_freq
        self.phase_complete = False
        self._episode_rewards: list[float] = []

    def _on_step(self) -> bool:
        # Collect episode rewards from info
        infos = self.locals.get("infos", [])
        for info in infos:
            ep_info = info.get("episode")
            if ep_info is not None:
                self._episode_rewards.append(ep_info["r"])

        if self.n_calls % self.check_freq == 0 and self._episode_rewards:
            avg = sum(self._episode_rewards[-100:]) / min(
                len(self._episode_rewards), 100
            )
            if self.verbose:
                print(
                    f"[{self.phase}] Step {self.num_timesteps} | "
                    f"Avg reward (last 100): {avg:.2f} | "
                    f"Threshold: {self.success_threshold:.2f}"
                )
            if avg >= self.success_threshold:
                self.phase_complete = True
                if self.verbose:
                    print(f"[{self.phase}] ✓ Phase complete!")

        return True


class SelfPlayCallback(BaseCallback):
    """Periodically saves the current policy to the opponent pool and
    swaps the opponent in the fight environment.
    """

    def __init__(
        self,
        opponent_pool,
        env,
        save_interval: int = 50000,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose)
        self.opponent_pool = opponent_pool
        self.env = env  # FightEnv or VecEnv wrapper
        self.save_interval = save_interval

    def _on_step(self) -> bool:
        if self.num_timesteps % self.save_interval == 0:
            # Save current policy to the pool
            tag = f"step{self.num_timesteps}"
            path = self.opponent_pool.add_policy(self.model, tag=tag)
            if self.verbose:
                print(
                    f"[self-play] Saved policy to pool: {path.name} "
                    f"(pool size: {len(self.opponent_pool)})"
                )

            # Swap opponent
            opp_fn = self.opponent_pool.sample_opponent_fn()
            self._set_opponent(opp_fn)

            if self.verbose:
                print("[self-play] Swapped opponent")

        return True

    def _set_opponent(self, opp_fn) -> None:
        """Set the opponent function on the unwrapped env(s)."""
        # Handle VecEnv wrapping
        env = self.env
        if hasattr(env, "envs"):
            for e in env.envs:
                unwrapped = e.unwrapped if hasattr(e, "unwrapped") else e
                if hasattr(unwrapped, "set_opponent_fn"):
                    unwrapped.set_opponent_fn(opp_fn)
        else:
            unwrapped = env.unwrapped if hasattr(env, "unwrapped") else env
            if hasattr(unwrapped, "set_opponent_fn"):
                unwrapped.set_opponent_fn(opp_fn)


class CheckpointCallback(BaseCallback):
    """Save model checkpoints periodically."""

    def __init__(
        self,
        save_dir: str | Path = "models",
        save_freq: int = 100000,
        name_prefix: str = "robo",
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose)
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.save_freq = save_freq
        self.name_prefix = name_prefix

    def _on_step(self) -> bool:
        if self.num_timesteps % self.save_freq == 0:
            path = self.save_dir / f"{self.name_prefix}_{self.num_timesteps}"
            self.model.save(str(path))
            if self.verbose:
                print(f"[checkpoint] Saved to {path}")
        return True
