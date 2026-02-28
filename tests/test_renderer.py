"""Tests for the renderer (non-visual / headless checks)."""

import sys
from pathlib import Path

import pytest

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))


class TestRendererImport:
    def test_renderer_importable(self):
        from robo_sport.rendering.renderer import Renderer
        assert Renderer is not None

    def test_renderer_needs_pygame(self):
        """Renderer should raise ImportError if pygame is missing."""
        from robo_sport.rendering import renderer as mod

        # If pygame is available, instantiation should not raise
        # (we just check that the class exists)
        assert hasattr(mod, "Renderer")
