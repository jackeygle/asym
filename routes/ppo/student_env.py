"""Rendered training environment for the RGB student.

Same physics sampling as TeacherEnv (wide physics, 0-4 distractors) plus per-episode
visual randomization that is wider than the local OOD-visual proxy in
experiments/compare.py: camera pose/target/FOV, key-light direction and colour,
headlight level, table texture, and block/dock/distractor colours.
Each step returns the RGB frame and proprio for the student and the
dock-frame teacher observation for labelling.
"""
from __future__ import annotations

import mujoco
import numpy as np

from asym_dock.env import AsymDockEnv as StarterEnv
from fixed_env import AsymDockEnv as FixedReset  # reset/step without TeacherEnv's state-only overrides
from asym_dock.scene import CAM_NOMINAL_POS, CAM_NOMINAL_TARGET, look_at_quat
from routes.ppo.state_env import _rot, keypoint_error, teacher_obs, TeacherEnv


class StudentEnv(TeacherEnv):
    def __init__(self, visual_rand: bool = True, wide_physics: bool = True, max_distractors: int = 4) -> None:
        super().__init__(wide_physics=wide_physics, near_start_prob=0.0, max_distractors=max_distractors,
                         enable_table_texture=True)
        self.visual_rand = visual_rand
        self._tex = self.model.texture("table_tex").id
        self._nominal_tex = self._tex_slice().copy()
        self._cam = self.model.camera("overhead")
        self._light0 = (self.model.light_dir[0].copy(), self.model.light_diffuse[0].copy(),
                        self.model.light_diffuse[1].copy(), self.model.vis.headlight.ambient.copy(),
                        self.model.vis.headlight.diffuse.copy())

    def _tex_slice(self):
        h, w = int(self.model.tex_height[self._tex]), int(self.model.tex_width[self._tex])
        a = int(self.model.tex_adr[self._tex])
        return self.model.tex_data[a : a + h * w * 3]

    def _apply_visuals(self, params, rng):
        super()._apply_visuals(params, rng)
        m = self.model
        if not self.visual_rand:
            self._cam.pos[:] = CAM_NOMINAL_POS
            self._cam.quat[:] = look_at_quat(CAM_NOMINAL_POS, CAM_NOMINAL_TARGET)
            self._cam.fovy[:] = 50.0
            (m.light_dir[0], m.light_diffuse[0], m.light_diffuse[1],
             m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:]) = self._light0
            self._tex_slice()[:] = self._nominal_tex
        else:
            v = np.random.default_rng(rng.integers(2**63))
            self._cam.pos[:] = CAM_NOMINAL_POS + v.uniform([-0.07, -0.06, -0.06], [0.07, 0.06, 0.06])
            tgt = CAM_NOMINAL_TARGET + np.r_[v.uniform(-0.04, 0.04, 2), 0.0]
            self._cam.quat[:] = look_at_quat(self._cam.pos, tgt)
            self._cam.fovy[:] = v.uniform(42.0, 58.0)
            d = np.r_[v.uniform(-0.8, 0.8, 2), -1.0]
            m.light_dir[0] = d / np.linalg.norm(d)
            m.light_diffuse[0] = v.uniform(0.35, 0.95) * v.uniform(0.85, 1.0, 3)
            m.light_diffuse[1] = v.uniform(0.1, 0.4, 3)
            m.vis.headlight.ambient[:] = v.uniform(0.2, 0.5)
            m.vis.headlight.diffuse[:] = v.uniform(0.2, 0.5)
            for g in self._block_geom_ids:
                m.geom_rgba[g, :3] = np.clip(np.array([0.82, 0.24, 0.18]) + v.uniform(-0.12, 0.12, 3), 0, 1)
            for g in self._dock_wall_geom_ids:
                m.geom_rgba[g, :3] = np.clip(np.array([0.14, 0.44, 0.36]) + v.uniform(-0.10, 0.10, 3), 0, 1)
            for ga, gb in self._dist_geom_ids:
                m.geom_rgba[[ga, gb], :3] = v.uniform(0.1, 0.85, 3)
            self._tex_slice()[:] = self._random_texture(v).ravel()
        if self._renderer is not None:
            mujoco.mjr_uploadTexture(m, self._renderer._mjr_context, self._tex)

    def _random_texture(self, v):
        h, w = int(self.model.tex_height[self._tex]), int(self.model.tex_width[self._tex])
        y, x = np.indices((h, w)) / np.array([h, w])[:, None, None]
        base = v.uniform(120, 225, 3)
        img = np.zeros((h, w, 3)) + base
        kind = v.integers(4)
        if kind == 0:  # sinusoidal stripes
            kx, ky = v.integers(1, 10, 2)
            img += v.uniform(5, 35) * np.sin(2 * np.pi * (kx * x + ky * y) + v.uniform(0, 6.3))[..., None]
        elif kind == 1:  # checker
            n = v.integers(4, 16)
            img += v.uniform(5, 30) * (((x * n).astype(int) + (y * n).astype(int)) % 2 * 2 - 1)[..., None]
        elif kind == 2:  # smooth blobs
            c = v.uniform(0, 1, (6, 2))
            f = sum(np.exp(-((x - a) ** 2 + (y - b) ** 2) / v.uniform(0.005, 0.05)) for a, b in c)
            img += v.uniform(10, 40) * (f[..., None] - f.mean()) * v.choice([-1, 1], 3)
        img += v.normal(0, v.uniform(0, 8), img.shape)  # grain
        return np.clip(img, 0, 255).astype(np.uint8)

    # rendering comes back for the student
    def _get_obs(self):
        return StarterEnv._get_obs(self)

    def reset(self, *, seed=None, options=None):
        obs, _ = FixedReset.reset(self, seed=seed)
        self.prev_a = np.zeros(2)
        self.is_near_start = False
        self._kp = keypoint_error(self)
        return obs["rgb"], obs["proprio"], teacher_obs(self, self.prev_a)

    def step_world(self, a_world):
        a_world = np.clip(np.asarray(a_world, dtype=np.float64), -1.0, 1.0)
        obs, _, term, trunc, info = FixedReset.step(self, a_world)
        self.prev_a = np.clip(_rot(-self.target_yaw) @ a_world, -1.0, 1.0)
        return obs["rgb"], obs["proprio"], teacher_obs(self, self.prev_a), term or trunc, info

