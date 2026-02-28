"""Shared pytest configuration and fixtures."""

# Pre-load all YAML configs before any Box2D usage to prevent SWIG
# memory corruption from interfering with PyYAML's SafeLoader internals.
from robo_sport.utils.config import load_arena_config, load_robot_config, load_training_config

_ARENA_CFG = load_arena_config()
_ROBOT_CFG = load_robot_config()
_TRAINING_CFG = load_training_config()
