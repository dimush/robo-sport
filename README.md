# Robo-Sport: 2D Robot Boxing with Reinforcement Learning

AI-powered 2D robot boxing simulator where anthropomorphic robots learn to stand, walk, and fight using reinforcement learning (PPO) and self-play.

## Features

- **2D Physics Simulation** — Box2D-based rigid body dynamics with gravity, friction, and collision detection
- **Anthropomorphic Robots** — 10-segment bodies with 9 motorized joints (head, torso, arms with elbows, legs with knees)
- **Reinforcement Learning** — Phased curriculum: stand → walk → fight using PPO (Stable-Baselines3)
- **Self-Play** — Opponent pool with prioritized sampling for robust fighting strategies
- **Real-time Visualization** — Pygame rendering with colored robot sprites, HUD, health bars

## Project Structure

```
robo-sport/
├── config/                 # YAML configuration files
│   ├── robot_config.yaml   # Robot body parameters
│   ├── training_config.yaml# Training hyperparameters
│   └── arena_config.yaml   # Arena & physics settings
├── robo_sport/             # Main package
│   ├── physics/            # Box2D world and robot body
│   ├── environment/        # Gymnasium environments (Stand, Walk, Fight)
│   ├── agent/              # Agent wrappers, self-play pool
│   ├── rendering/          # Pygame visualization
│   ├── training/           # Curriculum, rewards, callbacks
│   └── utils/              # Config loader, helpers
├── scripts/                # Training & visualization scripts
├── models/                 # Saved model checkpoints
└── tests/                  # Unit tests
```

## Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/robo-sport.git
cd robo-sport

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -e .
```

## Quick Start

### Train robots step by step

```bash
# Phase 1: Learn to stand
python scripts/train_stand.py

# Phase 2: Learn to walk (loads standing model)
python scripts/train_walk.py

# Phase 3: Learn to fight (self-play)
python scripts/train_fight.py
```

### Watch a fight

```bash
python scripts/watch_fight.py
```

### Run a tournament

```bash
python scripts/tournament.py
```

## Training Curriculum

1. **Stand** (~500K steps) — Robot learns to maintain upright posture under gravity
2. **Walk** (~1M steps) — Robot learns forward locomotion, initialized from standing policy
3. **Fight** (~5-10M steps) — Two robots fight, trained via self-play with opponent pool

## Tech Stack

- **Physics**: Box2D (pybox2d)
- **RL Framework**: Stable-Baselines3 + PyTorch
- **Environments**: Gymnasium
- **Rendering**: Pygame
- **Config**: PyYAML

## License

MIT
