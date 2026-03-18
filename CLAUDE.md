# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Simulation-first robotics project for the **LeKiwi mobile manipulator** (SIGRobotics-UIUC). The robot has 9 actuators (3 omni-wheels + 5 arm DOF + 1 gripper) and uses MuJoCo for physics simulation and HuggingFace LeRobot for ML/imitation learning.

The goal is autonomous navigation → object detection → pick-and-place.

## Architecture

There are two parallel codebases in this repo:

1. **`ekumen_lekiwi/`** — The primary, well-structured monorepo (Ekumen). Uses UV workspace with Python packages + Cargo for Rust. This is where active development happens.
2. **Top-level `scripts/`, `envs/`, `configs/`** — A simpler layer with custom Gymnasium environments and standalone scripts that reference the Ekumen MuJoCo assets.

### Ekumen Monorepo (`ekumen_lekiwi/`)

UV workspace (Python 3.11+) with these packages:
- **`packages/lekiwi_sim/`** — MuJoCo simulation; replicates LeRobot's `lekiwi_host` server over ZMQ so clients can't distinguish sim from real hardware
- **`packages/lekiwi_lerobot/`** — LeRobot integration: teleoperation, recording, training, replay
- **`packages/lekiwi_teleoperate/`** — Keyboard/leader-arm teleoperation interface
- **`dora/node_hub/`** — Dora distributed computing nodes (client, policy runner, action publisher)
- **`crates/`** — Rust packages (built with Cargo)

### Custom Gymnasium Env

`envs/lekiwi_grasp_env.py` wraps the Ekumen MuJoCo scene (`ekumen_lekiwi/packages/lekiwi_sim/lekiwi_sim/assets/scene.xml`) as a standard Gymnasium environment. Obs: joint pos/vel + base pose + target pos (+ optional wrist camera). Action: 9-dim normalized actuator commands.

## Build & Run Commands

### Ekumen monorepo (primary)

```bash
cd ekumen_lekiwi/

# Install all packages in dev mode
uv pip install -e .

# Run simulation server
uv run lekiwi_host_sim

# Run standalone MuJoCo viewer (no server)
uv run standalone_mujoco_sim

# Teleoperate
uv run lekiwi_teleoperate

# Record demonstrations
uv run lekiwi_lerobot_record --repo-id user/dataset --episodes 50

# Build Rust crates
cargo build

# Run all Python tests
uv run --all-packages pytest

# Run Rust tests
cargo test --workspace --all-targets
```

### Top-level scripts (use venv at `~/lekiwi_env`)

```bash
source ~/lekiwi_env/bin/activate
python scripts/test_sim.py      # sanity check
python scripts/teleop_sim.py    # keyboard teleoperation
```

## Linting & Code Quality

All checks run via pre-commit (configured in `ekumen_lekiwi/.pre-commit-config.yaml`):

```bash
cd ekumen_lekiwi/
pre-commit run --all-files
```

- **Python**: ruff (lint + format), mypy (strict mode, `--ignore-missing-imports`)
- **Rust**: `cargo fmt`, `cargo clippy` (warnings are errors), `cargo check`
- **ruff config**: `ekumen_lekiwi/ruff.toml` — 120 char line length, 4-space indent, target py310

## Dora Dataflows

```bash
cd ekumen_lekiwi/dora/lekiwi/graphs/
dora build dataflow.yml
dora run dataflow.yml --uv
```

## Key Details

- The sim server uses ZMQ to communicate with clients — same protocol as the real robot's `lekiwi_host`
- MuJoCo scene has two cameras: `camera_link` (base forward) and `wrist_camera_link` (wrist)
- Scene objects: blue_cube, red_cube, green_cube
- CI runs: pre-commit lint → cargo build+test → uv build+pytest (see `ekumen_lekiwi/.github/workflows/ci.yaml`)
