"""Training pipeline: curriculum, rewards, callbacks."""

from robo_sport.training.curriculum import train_stand, train_walk, train_fight
from robo_sport.training.self_play import OpponentPool
from robo_sport.training.callbacks import (
    CurriculumCallback,
    SelfPlayCallback,
    CheckpointCallback,
)

__all__ = [
    "train_stand",
    "train_walk",
    "train_fight",
    "OpponentPool",
    "CurriculumCallback",
    "SelfPlayCallback",
    "CheckpointCallback",
]
