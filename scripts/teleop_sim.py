#!/usr/bin/env python3
"""
teleop_sim.py — Keyboard teleoperation for the LeKiwi simulation.

Controls (press keys while the viewer window is focused):
  ── Base (omni-wheels) — AZERTY ─────────────────────
  Z / S          Forward / Backward
  Q / D          Strafe Left / Right
  A / E          Rotate CCW / CW

  ── Arm joints (SO-ARM100) ──────────────────────────
  T / G          Rotation    +/-
  Y / H          Pitch       +/-
  U / J          Elbow       +/-
  I / K          Wrist Pitch +/-
  O / L          Wrist Roll  +/-
  P / M          Jaw         open/close

  ── Misc ────────────────────────────────────────────
  R              Reset all controls
  C              Toggle camera (front / wrist)
  ESC            Quit

Usage:
    source ~/lekiwi_env/bin/activate
    python scripts/teleop_sim.py
"""

import os
import time
import numpy as np
import mujoco
import cv2

# ── Paths ─────────────────────────────────────────────────────────────────────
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

# ── Actuator indices ──────────────────────────────────────────────────────────
# [0] base_left_wheel  [1] base_right_wheel  [2] base_back_wheel
# [3] Rotation  [4] Pitch  [5] Elbow  [6] Wrist_Pitch  [7] Wrist_Roll  [8] Jaw
ACT_WHEEL_L   = 0
ACT_WHEEL_R   = 1
ACT_WHEEL_B   = 2
ACT_ROTATION  = 3
ACT_PITCH     = 4
ACT_ELBOW     = 5
ACT_WRIST_P   = 6
ACT_WRIST_R   = 7
ACT_JAW       = 8

WHEEL_SPEED = 2.0   # rad/s for base movement
ARM_STEP    = 0.025  # rad per keypress for arm joints

CAMERAS = ["front", "wrist"]
WINDOW_NAME = "LeKiwi Teleop"


def omni_wheel_ik(vx: float, vy: float, wz: float) -> np.ndarray:
    """Convert desired base velocity (vx, vy, wz) to three omni-wheel velocities."""
    sqrt3_2 = np.sqrt(3.0) / 2.0
    v_back  =  vx * 1.0 + vy * 0.0 + wz
    v_right = -vx * 0.5 + vy * sqrt3_2 + wz
    v_left  = -vx * 0.5 - vy * sqrt3_2 + wz
    return np.array([v_left, v_right, v_back])


def main():
    print("Loading model ...")
    assert os.path.exists(SCENE_XML), f"MJCF not found: {SCENE_XML}"
    model = mujoco.MjModel.from_xml_path(SCENE_XML)
    data = mujoco.MjData(model)
    print(f"Model loaded: {model.njnt} joints, {model.nu} actuators")

    renderer = mujoco.Renderer(model, height=720, width=1280)
    ctrl = np.zeros(model.nu, dtype=np.float64)
    ctrl_lo = model.actuator_ctrlrange[:, 0]
    ctrl_hi = model.actuator_ctrlrange[:, 1]

    cam_idx = 0
    dt = model.opt.timestep

    print()
    print("=" * 56)
    print("  LeKiwi Teleop — AZERTY")
    print("=" * 56)
    print("  Base:  Z/S=fwd/back  Q/D=strafe  A/E=rotate")
    print("  Arm:   T/G=Rot  Y/H=Pitch  U/J=Elbow")
    print("         I/K=WristP  O/L=WristR  P/M=Jaw")
    print("  R=reset  C=camera  ESC=quit")
    print("=" * 56)
    print()
    print("  Press keys in the OpenCV window!")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    t0 = time.perf_counter()
    step = 0

    while True:
        # Apply controls and step physics
        data.ctrl[:] = np.clip(ctrl, ctrl_lo, ctrl_hi)
        mujoco.mj_step(model, data)
        step += 1

        # Render at ~30fps (every ~33ms of sim time)
        if step % max(1, int(1.0 / (30.0 * dt))) == 0:
            renderer.update_scene(data, camera=CAMERAS[cam_idx])
            frame = renderer.render()
            # MuJoCo renders RGB, OpenCV expects BGR
            cv2.imshow(WINDOW_NAME, frame[:, :, ::-1])

        # Poll keyboard (1ms wait — non-blocking)
        raw_key = cv2.waitKey(1)
        key = raw_key & 0xFF

        if key == 27:  # ESC
            break

        # Reset wheels each frame (stop when no key held)
        vx, vy, wz = 0.0, 0.0, 0.0
        wheel_pressed = False

        # ── Base (AZERTY: ZQSD) ───────────────────────
        if   key == ord('z'): vx = +WHEEL_SPEED; wheel_pressed = True
        elif key == ord('s'): vx = -WHEEL_SPEED; wheel_pressed = True
        elif key == ord('q'): vy = -WHEEL_SPEED; wheel_pressed = True
        elif key == ord('d'): vy = +WHEEL_SPEED; wheel_pressed = True
        elif key == ord('a'): wz = +WHEEL_SPEED; wheel_pressed = True
        elif key == ord('e'): wz = -WHEEL_SPEED; wheel_pressed = True

        # ── Arm (letter pairs) ────────────────────────
        elif key == ord('t'): ctrl[ACT_ROTATION] += ARM_STEP
        elif key == ord('g'): ctrl[ACT_ROTATION] -= ARM_STEP
        elif key == ord('y'): ctrl[ACT_PITCH]    += ARM_STEP
        elif key == ord('h'): ctrl[ACT_PITCH]    -= ARM_STEP
        elif key == ord('u'): ctrl[ACT_ELBOW]    += ARM_STEP
        elif key == ord('j'): ctrl[ACT_ELBOW]    -= ARM_STEP
        elif key == ord('i'): ctrl[ACT_WRIST_P]  += ARM_STEP
        elif key == ord('k'): ctrl[ACT_WRIST_P]  -= ARM_STEP
        elif key == ord('o'): ctrl[ACT_WRIST_R]  += ARM_STEP
        elif key == ord('l'): ctrl[ACT_WRIST_R]  -= ARM_STEP
        elif key == ord('p'): ctrl[ACT_JAW]      += 0.01
        elif key == ord('m'): ctrl[ACT_JAW]      -= 0.01

        # ── Misc ──────────────────────────────────────
        elif key == ord('r'): ctrl[:] = 0.0
        elif key == ord('c'): cam_idx = (cam_idx + 1) % len(CAMERAS)

        if wheel_pressed:
            wheels = omni_wheel_ik(vx, vy, wz)
            ctrl[ACT_WHEEL_L] = wheels[0]
            ctrl[ACT_WHEEL_R] = wheels[1]
            ctrl[ACT_WHEEL_B] = wheels[2]
        else:
            # Stop wheels when no base key is pressed
            ctrl[ACT_WHEEL_L] = 0.0
            ctrl[ACT_WHEEL_R] = 0.0
            ctrl[ACT_WHEEL_B] = 0.0

        # Real-time pacing
        target = step * dt
        elapsed = time.perf_counter() - t0
        if target > elapsed:
            time.sleep(target - elapsed)

    renderer.close()
    cv2.destroyAllWindows()
    print("\nTeleop stopped.")


if __name__ == "__main__":
    main()
