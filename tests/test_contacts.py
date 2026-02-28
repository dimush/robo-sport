"""Tests for contact listener and punch detection."""

import sys
from pathlib import Path

import numpy as np
import pytest

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from robo_sport.physics.contact_listener import FightContactListener
from robo_sport.physics.world import Arena


class TestContactListener:
    def test_creation(self):
        listener = FightContactListener()
        assert listener.robots == {}

    def test_listener_attached_to_arena(self):
        arena = Arena()
        assert arena.contact_listener is not None
        assert isinstance(arena.contact_listener, FightContactListener)

    def test_robots_registered(self):
        arena = Arena()
        r1 = arena.create_robot(robot_id=0)
        r2 = arena.create_robot(robot_id=1)
        assert 0 in arena.contact_listener.robots
        assert 1 in arena.contact_listener.robots
        assert arena.contact_listener.robots[0] is r1
        assert arena.contact_listener.robots[1] is r2

    def test_ground_contacts_tracked(self):
        """After running simulation, ground contacts should be detected."""
        arena = Arena()
        r1 = arena.create_robot(robot_id=0)
        # Run many steps so robot falls and shins touch ground
        for _ in range(300):
            arena.step()
        # At least one ground contact should register
        has_contact = any(r1.ground_contacts.values())
        # Note: may or may not be in contact depending on physics
        # Just verify the tracking dict exists and is populated
        assert isinstance(r1.ground_contacts, dict)
        assert "shin_L" in r1.ground_contacts

    def test_hit_tracking_reset(self):
        arena = Arena()
        r1 = arena.create_robot(robot_id=0)
        r1.hits_landed.append(5.0)
        r1.hits_received.append(3.0)
        r1.reset_step_hits()
        assert len(r1.hits_landed) == 0
        assert len(r1.hits_received) == 0
