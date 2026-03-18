# LeKiwi Simulation Project

Simulation-first robotics project for the **LeKiwi mobile manipulator**
(SIGRobotics-UIUC) using **MuJoCo** and **HuggingFace LeRobot**.

## Goal
Autonomous in-house navigation → object detection → pick-and-place into a box.

## Environment
- OS: Ubuntu 22.04 LTS (AArch64)
- Python: 3.10.12 (venv at `~/lekiwi_env`)
- MuJoCo: 3.6.0
- LeRobot: 0.4.4
- PyTorch: 2.10.0+cpu

## Structure
```
lekiwi_project/
├── ekumen_lekiwi/      Ekumen MuJoCo model (primary) — best omni-wheel physics
├── lekiwi_sim/         SIGRobotics model (CAD export)
├── envs/               Custom Gymnasium environments
│   └── lekiwi_grasp_env.py
├── scripts/
│   ├── test_sim.py     Sanity check: loads sim, renders cameras
│   ├── teleop_sim.py   Keyboard teleoperation
│   └── train.py        Training launcher (placeholder)
├── configs/            Training configs (YAML)
├── data/               Recorded LeRobot datasets
├── models/             Trained policy checkpoints
└── requirements.txt
```

## Quick Start
```bash
source ~/lekiwi_env/bin/activate
cd ~/lekiwi_project

# Run simulation sanity check
python scripts/test_sim.py

# Keyboard teleoperation
python scripts/teleop_sim.py
```

## Robot Model (Ekumen scene.xml)
- **9 actuators**: 3 omni-wheels + 5 arm DOF + 1 gripper
- **Cameras**: `camera_link` (base forward), `wrist_camera_link` (wrist)
- **Objects**: blue_cube, red_cube, green_cube in scene
