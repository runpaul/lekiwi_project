#!/usr/bin/env python3
"""
test_sim.py — LeKiwi simulation sanity check.

What it does:
  1. Loads the Ekumen LeKiwi MuJoCo scene
  2. Prints all joint names + ranges
  3. Prints all actuator names + ctrl ranges
  4. Runs 5 seconds of simulation with random small control inputs
  5. Renders camera frames → PNG (requires OpenGL backend, see note below)
  6. Saves a matplotlib state visualisation as fallback if OpenGL unavailable
  7. Prints the final base position

Rendering setup (one-time, requires sudo):
    # Option A — OSMesa (headless software rendering):
    sudo apt-get install libosmesa6
    export MUJOCO_GL=osmesa

    # Option B — On a machine with a display:
    export DISPLAY=:0  (or just run normally with a GUI)

Usage:
    # With OSMesa:
    MUJOCO_GL=osmesa python scripts/test_sim.py

    # Headless fallback (no GL needed):
    python scripts/test_sim.py
"""

import os
import sys
import time
import numpy as np

# ── Paths ────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
SCENE_XML = os.path.join(
    PROJECT_DIR,
    "ekumen_lekiwi",
    "packages",
    "lekiwi_sim",
    "lekiwi_sim",
    "assets",
    "scene.xml",
)
OUTPUT_DIR = os.path.join(PROJECT_DIR, "data")
os.makedirs(OUTPUT_DIR, exist_ok=True)

import mujoco


def try_render_cameras(model, data) -> bool:
    """Attempt to render front and wrist cameras; returns True on success."""
    import imageio
    try:
        renderer = mujoco.Renderer(model, height=480, width=640)
        for cam_name, fname in [("front", "base_camera.png"), ("wrist", "wrist_camera.png")]:
            cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
            if cam_id < 0:
                print(f"      WARNING: camera '{cam_name}' not found, skipping.")
                continue
            renderer.update_scene(data, camera=cam_name)
            frame = renderer.render()
            out_path = os.path.join(OUTPUT_DIR, fname)
            imageio.imwrite(out_path, frame)
            print(f"      {cam_name} camera  → {out_path}  ({frame.shape})  ✓")
        renderer.close()
        return True
    except Exception as e:
        print(f"      OpenGL rendering not available: {e}")
        print("      → Install libosmesa6 and set MUJOCO_GL=osmesa for headless rendering")
        return False


def render_state_charts(model, data, qpos_history: np.ndarray) -> None:
    """Fallback: save joint-state time-series as PNG using matplotlib."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dt = model.opt.timestep
    t = np.arange(len(qpos_history)) * dt

    # Only plot named joints with non-zero range
    joint_names = []
    joint_idx = []
    qpos_offsets = []
    for i in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or ""
        lo, hi = model.jnt_range[i]
        qpos_adr = model.jnt_qposadr[i]
        if name and (lo != 0 or hi != 0):
            joint_names.append(name)
            joint_idx.append(i)
            qpos_offsets.append(qpos_adr)

    if not joint_names:
        print("      No named DOF joints to chart.")
        return

    n = len(joint_names)
    fig, axes = plt.subplots(n, 1, figsize=(12, 2.5 * n), sharex=True)
    if n == 1:
        axes = [axes]

    for ax, name, qidx in zip(axes, joint_names, qpos_offsets):
        ax.plot(t, qpos_history[:, qidx], lw=1.2)
        ax.set_ylabel(name, fontsize=9)
        ax.grid(True, alpha=0.4)

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("LeKiwi — Joint Positions During Sim", fontsize=12)
    plt.tight_layout()

    out_path = os.path.join(OUTPUT_DIR, "joint_state_chart.png")
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"      State chart (fallback) → {out_path}  ✓")


def main():
    print("=" * 60)
    print("  LeKiwi Simulation Sanity Check")
    print("=" * 60)

    # ── 1. Load model ─────────────────────────────────────────────────────────
    print(f"\n[1/6] Loading MJCF:\n      {SCENE_XML}")
    assert os.path.exists(SCENE_XML), f"Scene XML not found: {SCENE_XML}"
    model = mujoco.MjModel.from_xml_path(SCENE_XML)
    data = mujoco.MjData(model)
    print(f"      {model.nbody} bodies, {model.ngeom} geoms, "
          f"{model.ncam} cameras  ✓")

    # ── 2. Joint names & ranges ───────────────────────────────────────────────
    print(f"\n[2/6] Joints ({model.njnt}):")
    for i in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or "<free>"
        lo, hi = model.jnt_range[i]
        print(f"      [{i:2d}] {name:<30s}  [{lo:+.3f}, {hi:+.3f}]")

    # ── 3. Actuator names & ranges ────────────────────────────────────────────
    print(f"\n[3/6] Actuators ({model.nu}):")
    for i in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "<unnamed>"
        lo, hi = model.actuator_ctrlrange[i]
        print(f"      [{i:2d}] {name:<30s}  ctrl=[{lo:+.3f}, {hi:+.3f}]")

    # ── 4. Run 5 seconds of simulation ────────────────────────────────────────
    sim_duration = 5.0
    dt = model.opt.timestep
    n_steps = int(sim_duration / dt)
    print(f"\n[4/6] Simulating {sim_duration}s ({n_steps} steps, dt={dt:.4f}s) ...")

    rng = np.random.default_rng(42)
    qpos_history = []

    t0 = time.perf_counter()
    for _ in range(n_steps):
        ctrl_lo = model.actuator_ctrlrange[:, 0]
        ctrl_hi = model.actuator_ctrlrange[:, 1]
        data.ctrl[:] = rng.uniform(ctrl_lo * 0.05, ctrl_hi * 0.05)
        mujoco.mj_step(model, data)
        qpos_history.append(data.qpos.copy())
    elapsed = time.perf_counter() - t0
    qpos_history = np.array(qpos_history)
    print(f"      Done in {elapsed:.2f}s  "
          f"(real-time factor: {sim_duration/elapsed:.1f}x)  ✓")

    # ── 5. Render cameras (GL-dependent) ─────────────────────────────────────
    print(f"\n[5/6] Rendering cameras ...")
    gl_ok = try_render_cameras(model, data)
    if not gl_ok:
        render_state_charts(model, data, qpos_history)

    # ── 6. Final base position ────────────────────────────────────────────────
    print(f"\n[6/6] Final robot base position:")
    try:
        base_pos = data.body("base_plate_layer_1_link").xpos
    except Exception:
        base_pos = data.qpos[:3]
    print(f"      x={base_pos[0]:+.6f}  y={base_pos[1]:+.6f}  z={base_pos[2]:+.6f}")

    print("\n" + "=" * 60)
    print("  All checks passed  ✓")
    if not gl_ok:
        print("  NOTE: Install libosmesa6 + set MUJOCO_GL=osmesa for camera renders")
    print("=" * 60)


if __name__ == "__main__":
    main()
