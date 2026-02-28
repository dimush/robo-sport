#!/usr/bin/env python3
"""Train Phase 2: Robot learns to walk forward."""

import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from robo_sport.training.curriculum import train_walk


def main():
    print("=" * 60)
    print("  ROBO-SPORT — Phase 2: Walking Training")
    print("=" * 60)
    model = train_walk()
    print("\nTraining complete! Model saved to models/walk_final.zip")


if __name__ == "__main__":
    main()
