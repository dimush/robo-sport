"""Tests for the training pipeline components."""

import sys
from pathlib import Path

import numpy as np
import pytest

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from robo_sport.training.self_play import OpponentPool
from robo_sport.physics.robot_body import NUM_JOINTS


class TestOpponentPool:
    def test_creation(self, tmp_path):
        pool = OpponentPool(pool_dir=tmp_path / "pool")
        assert len(pool) == 0
        assert (tmp_path / "pool").exists()

    def test_random_fn_when_empty(self, tmp_path):
        pool = OpponentPool(pool_dir=tmp_path / "pool")
        fn = pool.sample_opponent_fn()
        obs = np.zeros(26, dtype=np.float32)
        action = fn(obs)
        assert action.shape == (NUM_JOINTS,)
        assert action.dtype == np.float32

    def test_add_and_sample(self, tmp_path):
        """Add a mock model and sample from pool."""

        class MockModel:
            def save(self, path):
                # Create a dummy .zip file
                Path(f"{path}.zip").write_bytes(b"fake_model")

        pool = OpponentPool(pool_dir=tmp_path / "pool", pool_size=5)
        mock = MockModel()
        path = pool.add_policy(mock, tag="test")
        assert path.name.endswith(".zip")
        assert len(pool) == 1

    def test_pool_size_limit(self, tmp_path):
        """Pool should evict oldest when over capacity."""

        class MockModel:
            def save(self, path):
                Path(f"{path}.zip").write_bytes(b"fake")

        pool = OpponentPool(pool_dir=tmp_path / "pool", pool_size=3)
        mock = MockModel()

        for i in range(5):
            pool.add_policy(mock, tag=f"step{i}")

        assert len(pool) <= 3


class TestCallbackImports:
    """Verify callback classes can be imported and instantiated."""

    def test_curriculum_callback(self):
        from robo_sport.training.callbacks import CurriculumCallback

        cb = CurriculumCallback(phase="stand", success_threshold=500)
        assert cb.phase == "stand"
        assert cb.success_threshold == 500
        assert not cb.phase_complete

    def test_checkpoint_callback(self, tmp_path):
        from robo_sport.training.callbacks import CheckpointCallback

        cb = CheckpointCallback(
            save_dir=tmp_path / "checkpoints",
            save_freq=1000,
            name_prefix="test",
        )
        assert cb.save_dir == tmp_path / "checkpoints"
        assert cb.save_freq == 1000


class TestCurriculumImports:
    """Verify curriculum functions are importable."""

    def test_train_stand_importable(self):
        from robo_sport.training.curriculum import train_stand
        assert callable(train_stand)

    def test_train_walk_importable(self):
        from robo_sport.training.curriculum import train_walk
        assert callable(train_walk)

    def test_train_fight_importable(self):
        from robo_sport.training.curriculum import train_fight
        assert callable(train_fight)
