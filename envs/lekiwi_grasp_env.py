"""
LeKiwiGraspEnv — Gymnasium environment for the LeKiwi robot grasping task.

Observation space:
    - Joint positions (9,)
    - Joint velocities (9,)
    - Base pose (3,) [x, y, z]
    - Target object position (3,)
    - Wrist camera RGB (H, W, 3) — optional

Action space:
    - Actuator commands (9,) [3 wheels + 5 arm + 1 gripper], normalized [-1, 1]

Task:
    The robot must navigate to a coloured cube on the floor, pick it up
    with its arm, and place it into a goal box.
"""

import os
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

# Path to the primary Ekumen MuJoCo scene
_SCENE_XML = os.path.join(
    os.path.dirname(__file__),
    "..",
    "ekumen_lekiwi",
    "packages",
    "lekiwi_sim",
    "lekiwi_sim",
    "assets",
    "scene.xml",
)


class LeKiwiGraspEnv(gym.Env):
    """Minimal Gymnasium wrapper around the LeKiwi MuJoCo scene."""

    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 50}

    def __init__(self, render_mode: str | None = None, max_episode_steps: int = 500):
        super().__init__()
        self.render_mode = render_mode
        self.max_episode_steps = max_episode_steps
        self._step_count = 0

        xml_path = os.path.abspath(_SCENE_XML)
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        # Renderer (lazy init)
        self._renderer = None

        # --- Action space: 9 actuators, normalised to [-1, 1] ---
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.model.nu,), dtype=np.float32
        )

        # --- Observation space ---
        n_obs = self.model.njnt * 2 + 3 + 3  # qpos + qvel + base_pos + target_pos
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(n_obs,), dtype=np.float32
        )

    # ------------------------------------------------------------------
    # Gymnasium interface
    # ------------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self._step_count = 0
        obs = self._get_obs()
        info = {}
        return obs, info

    def step(self, action: np.ndarray):
        # Denormalise from [-1, 1] to actuator ctrl range
        ctrl_min = self.model.actuator_ctrlrange[:, 0]
        ctrl_max = self.model.actuator_ctrlrange[:, 1]
        self.data.ctrl[:] = ctrl_min + (action + 1.0) / 2.0 * (ctrl_max - ctrl_min)

        mujoco.mj_step(self.model, self.data)
        self._step_count += 1

        obs = self._get_obs()
        reward = self._compute_reward()
        terminated = self._is_terminated()
        truncated = self._step_count >= self.max_episode_steps
        info = {}

        return obs, reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_camera("base_camera")
        return None

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # ------------------------------------------------------------------
    # Internal helpers (TODO: flesh these out)
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        qpos = self.data.qpos.copy().astype(np.float32)
        qvel = self.data.qvel.copy().astype(np.float32)
        base_pos = self.data.body("base_plate_layer_1_link").xpos.copy().astype(np.float32)
        # Target: blue cube
        try:
            target_pos = self.data.body("blue_cube").xpos.copy().astype(np.float32)
        except Exception:
            target_pos = np.zeros(3, dtype=np.float32)
        return np.concatenate([qpos, qvel, base_pos, target_pos])

    def _compute_reward(self) -> float:
        """TODO: distance-to-cube shaping + grasp + placement reward."""
        return 0.0

    def _is_terminated(self) -> bool:
        """TODO: check if cube has been placed in goal."""
        return False

    def _render_camera(self, camera_name: str, width: int = 640, height: int = 480) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._renderer.update_scene(self.data, camera=camera_name)
        return self._renderer.render()
