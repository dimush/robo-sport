#!/usr/bin/env python3
"""Train Phase 1: Robot learns to stand upright."""

import sys
from pathlib import Path

# Ensure project root is on sys.path
_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from robo_sport.training.curriculum import train_stand


def main():
    print("=" * 60)
    print("  ROBO-SPORT — Phase 1: Standing Training")
    print("=" * 60)
    model = train_stand()
    print("\nTraining complete! Model saved to models/stand_final.zip")


if __name__ == "__main__":
    main()
