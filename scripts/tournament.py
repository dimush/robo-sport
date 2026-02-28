#!/usr/bin/env python3
"""Tournament: round-robin fights between models in the opponent pool."""

import sys
from pathlib import Path
from itertools import combinations

import numpy as np

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from robo_sport.environment.fight_env import FightEnv
from robo_sport.physics.robot_body import NUM_JOINTS
from robo_sport.utils.config import load_arena_config, load_training_config


def load_model(path: Path):
    from stable_baselines3 import PPO

    model = PPO.load(str(path))

    def predict_fn(obs: np.ndarray) -> np.ndarray:
        action, _ = model.predict(obs, deterministic=True)
        return action

    return predict_fn


def run_fight(agent_fn, opp_fn, arena_cfg, train_cfg, max_steps=3000):
    """Run one fight, return (agent_hp, opp_hp, steps)."""
    env = FightEnv(
        opponent_fn=opp_fn,
        arena_config=arena_cfg,
        training_config=train_cfg,
    )
    obs, _ = env.reset()
    terminated = False
    truncated = False
    steps = 0

    while not terminated and not truncated and steps < max_steps:
        action = agent_fn(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1

    agent_hp = info.get("agent_hp", 0)
    opp_hp = info.get("opponent_hp", 0)
    env.close()
    return agent_hp, opp_hp, steps


def main():
    arena_cfg = load_arena_config()
    train_cfg = load_training_config()

    # Collect all models
    models_dir = Path("models")
    pool_dir = models_dir / "opponent_pool"

    model_paths: list[Path] = []
    for p in [models_dir / "fight_final.zip", models_dir / "walk_final.zip"]:
        if p.exists():
            model_paths.append(p)
    if pool_dir.exists():
        model_paths.extend(sorted(pool_dir.glob("*.zip")))

    if len(model_paths) < 2:
        print(f"Need at least 2 models for tournament, found {len(model_paths)}")
        print("Train some models first!")
        return

    print(f"Tournament with {len(model_paths)} models:")
    for i, p in enumerate(model_paths):
        print(f"  [{i}] {p.name}")

    # Load all
    fns = {p.name: load_model(p) for p in model_paths}
    names = list(fns.keys())

    # Round-robin
    wins: dict[str, int] = {n: 0 for n in names}
    results: list[str] = []

    total_matches = len(list(combinations(names, 2)))
    match_num = 0

    for n1, n2 in combinations(names, 2):
        match_num += 1
        print(f"\nMatch {match_num}/{total_matches}: {n1} vs {n2}")

        a_hp, o_hp, steps = run_fight(fns[n1], fns[n2], arena_cfg, train_cfg)
        print(f"  Result: {n1} HP={a_hp:.0f}, {n2} HP={o_hp:.0f} ({steps} steps)")

        if a_hp > o_hp:
            wins[n1] += 1
            results.append(f"{n1} > {n2}")
        elif o_hp > a_hp:
            wins[n2] += 1
            results.append(f"{n2} > {n1}")
        else:
            results.append(f"{n1} = {n2} (draw)")

    # Leaderboard
    print("\n" + "=" * 50)
    print("  TOURNAMENT RESULTS")
    print("=" * 50)
    ranking = sorted(wins.items(), key=lambda x: -x[1])
    for rank, (name, w) in enumerate(ranking, 1):
        print(f"  #{rank} {name}: {w} wins")

    print(f"\nChampion: {ranking[0][0]} 🏆")


if __name__ == "__main__":
    main()
