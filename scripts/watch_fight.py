#!/usr/bin/env python3
"""Watch a fight between two trained robots (or random agents)."""

import sys
import time
from pathlib import Path

import numpy as np

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from robo_sport.environment.fight_env import FightEnv
from robo_sport.physics.robot_body import NUM_JOINTS
from robo_sport.utils.config import load_arena_config, load_training_config


def load_model(path: str | Path):
    """Load an SB3 PPO model, return predict function."""
    from stable_baselines3 import PPO

    model = PPO.load(str(path))

    def predict_fn(obs: np.ndarray) -> np.ndarray:
        action, _ = model.predict(obs, deterministic=True)
        return action

    return predict_fn


def random_policy(obs: np.ndarray) -> np.ndarray:
    return np.random.uniform(-1, 1, size=(NUM_JOINTS,)).astype(np.float32)


def main():
    models_dir = Path("models")
    arena_cfg = load_arena_config()
    train_cfg = load_training_config()

    # Try to load the fight model for agent
    fight_path = models_dir / "fight_final.zip"
    walk_path = models_dir / "walk_final.zip"

    if fight_path.exists():
        print(f"Loading agent from {fight_path}")
        agent_fn = load_model(fight_path)
    elif walk_path.exists():
        print(f"Loading agent from {walk_path}")
        agent_fn = load_model(walk_path)
    else:
        print("No trained model found, using random agent")
        agent_fn = random_policy

    # Opponent: try fight model, else random
    opp_fight = models_dir / "fight_final.zip"
    if opp_fight.exists():
        print(f"Loading opponent from {opp_fight}")
        opp_fn = load_model(opp_fight)
    else:
        print("Using random opponent")
        opp_fn = random_policy

    env = FightEnv(
        render_mode="human",
        opponent_fn=opp_fn,
        arena_config=arena_cfg,
        training_config=train_cfg,
    )

    print("\n" + "=" * 50)
    print("  ROBO-SPORT — FIGHT!")
    print("  Close the window to exit")
    print("=" * 50 + "\n")

    num_fights = 0
    while True:
        num_fights += 1
        print(f"\n--- Round {num_fights} ---")
        obs, info = env.reset()
        terminated = False
        truncated = False
        total_reward = 0.0
        steps = 0

        while not terminated and not truncated:
            action = agent_fn(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            env.render()

        print(
            f"Round {num_fights} ended: steps={steps}, reward={total_reward:.1f}, "
            f"agent_hp={info.get('agent_hp', '?'):.0f}, "
            f"opponent_hp={info.get('opponent_hp', '?'):.0f}"
        )
        time.sleep(1.0)

    env.close()


if __name__ == "__main__":
    main()
