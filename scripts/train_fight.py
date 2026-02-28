#!/usr/bin/env python3
"""Train Phase 3: Robot learns to fight via self-play."""

import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from robo_sport.training.curriculum import train_fight


def main():
    print("=" * 60)
    print("  ROBO-SPORT — Phase 3: Fight Training (Self-Play)")
    print("=" * 60)
    model = train_fight()
    print("\nTraining complete! Model saved to models/fight_final.zip")


if __name__ == "__main__":
    main()
