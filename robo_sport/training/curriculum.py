"""Curriculum manager: orchestrates phased training (stand → walk → fight)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from robo_sport.environment.stand_env import StandEnv
from robo_sport.environment.walk_env import WalkEnv
from robo_sport.environment.fight_env import FightEnv
from robo_sport.training.callbacks import (
    CheckpointCallback,
    CurriculumCallback,
    SelfPlayCallback,
)
from robo_sport.training.self_play import OpponentPool
from robo_sport.utils.config import load_training_config, load_arena_config


def _make_ppo(env, cfg: dict[str, Any], tb_log: str | None = None) -> PPO:
    """Create a PPO agent from the common config section."""
    c = cfg["common"]
    return PPO(
        "MlpPolicy",
        env,
        learning_rate=c["learning_rate"],
        gamma=c["gamma"],
        gae_lambda=c["gae_lambda"],
        clip_range=c["clip_range"],
        ent_coef=c["ent_coef"],
        vf_coef=c["vf_coef"],
        max_grad_norm=c["max_grad_norm"],
        batch_size=c["batch_size"],
        n_epochs=c["n_epochs"],
        n_steps=c["n_steps"],
        device=c["device"],
        tensorboard_log=tb_log,
        verbose=1,
    )


def train_stand(
    training_config: dict[str, Any] | None = None,
    arena_config: dict[str, Any] | None = None,
    model_path: str | Path | None = None,
) -> PPO:
    """Phase 1: Train robot to stand.

    Returns the trained PPO model.
    """
    tcfg = training_config or load_training_config()
    acfg = arena_config or load_arena_config()
    pcfg = tcfg["phases"]["stand"]
    ckpt = tcfg["checkpoints"]

    env = Monitor(StandEnv(arena_config=acfg, training_config=tcfg))

    if model_path and Path(model_path).exists():
        model = PPO.load(str(model_path), env=env)
        print(f"[stand] Loaded existing model from {model_path}")
    else:
        model = _make_ppo(env, tcfg, tb_log=ckpt.get("tensorboard_log"))

    callbacks = [
        CurriculumCallback(
            phase="stand",
            success_threshold=pcfg.get("success_threshold", 800),
        ),
        CheckpointCallback(
            save_dir=ckpt["save_dir"],
            save_freq=ckpt["save_freq"],
            name_prefix="stand",
        ),
    ]

    model.learn(
        total_timesteps=pcfg["total_timesteps"],
        callback=callbacks,
    )

    save_path = Path(ckpt["save_dir"]) / "stand_final"
    model.save(str(save_path))
    print(f"[stand] Final model saved to {save_path}")

    env.close()
    return model


def train_walk(
    training_config: dict[str, Any] | None = None,
    arena_config: dict[str, Any] | None = None,
    stand_model_path: str | Path | None = None,
) -> PPO:
    """Phase 2: Train robot to walk (initialized from standing policy).

    Returns the trained PPO model.
    """
    tcfg = training_config or load_training_config()
    acfg = arena_config or load_arena_config()
    pcfg = tcfg["phases"]["walk"]
    ckpt = tcfg["checkpoints"]

    env = Monitor(WalkEnv(arena_config=acfg, training_config=tcfg))

    # Try to load standing model as initialization
    stand_path = stand_model_path or Path(ckpt["save_dir"]) / "stand_final.zip"
    if Path(stand_path).exists():
        model = PPO.load(str(stand_path), env=env)
        print(f"[walk] Initialized from standing model: {stand_path}")
    else:
        print("[walk] No standing model found, training from scratch")
        model = _make_ppo(env, tcfg, tb_log=ckpt.get("tensorboard_log"))

    callbacks = [
        CurriculumCallback(
            phase="walk",
            success_threshold=pcfg.get("success_threshold", 1500),
        ),
        CheckpointCallback(
            save_dir=ckpt["save_dir"],
            save_freq=ckpt["save_freq"],
            name_prefix="walk",
        ),
    ]

    model.learn(
        total_timesteps=pcfg["total_timesteps"],
        callback=callbacks,
    )

    save_path = Path(ckpt["save_dir"]) / "walk_final"
    model.save(str(save_path))
    print(f"[walk] Final model saved to {save_path}")

    env.close()
    return model


def train_fight(
    training_config: dict[str, Any] | None = None,
    arena_config: dict[str, Any] | None = None,
    walk_model_path: str | Path | None = None,
) -> PPO:
    """Phase 3: Train robot to fight via self-play.

    Returns the trained PPO model.
    """
    tcfg = training_config or load_training_config()
    acfg = arena_config or load_arena_config()
    pcfg = tcfg["phases"]["fight"]
    ckpt = tcfg["checkpoints"]
    sp_cfg = tcfg["self_play"]

    # Opponent pool
    pool = OpponentPool(
        pool_dir=Path(ckpt["save_dir"]) / "opponent_pool",
        pool_size=sp_cfg["pool_size"],
        recent_bias=sp_cfg["recent_bias"],
        num_recent=sp_cfg["num_recent"],
    )

    # Initial opponent from pool (or random)
    opp_fn = pool.sample_opponent_fn()

    env = Monitor(
        FightEnv(
            opponent_fn=opp_fn,
            arena_config=acfg,
            training_config=tcfg,
        )
    )

    # Try to load walk model
    walk_path = walk_model_path or Path(ckpt["save_dir"]) / "walk_final.zip"
    if Path(walk_path).exists():
        model = PPO.load(str(walk_path), env=env)
        print(f"[fight] Initialized from walking model: {walk_path}")
    else:
        print("[fight] No walking model found, training from scratch")
        model = _make_ppo(env, tcfg, tb_log=ckpt.get("tensorboard_log"))

    callbacks = [
        SelfPlayCallback(
            opponent_pool=pool,
            env=env,
            save_interval=sp_cfg["save_interval"],
        ),
        CheckpointCallback(
            save_dir=ckpt["save_dir"],
            save_freq=ckpt["save_freq"],
            name_prefix="fight",
        ),
    ]

    model.learn(
        total_timesteps=pcfg["total_timesteps"],
        callback=callbacks,
    )

    save_path = Path(ckpt["save_dir"]) / "fight_final"
    model.save(str(save_path))
    print(f"[fight] Final model saved to {save_path}")

    env.close()
    return model
