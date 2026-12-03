"""Residual-RL training environment: geometric controller + learned correction.

The controller and the actor both see *simulated pose estimates*: the dock estimate
gets a fixed per-episode error (deployment averages the first frames and freezes it),
the block estimate gets fresh per-step noise, a per-episode bias and rare outliers,
roughly matching the RGB pose CNN (median ~0.7 cm, ~3 deg). The critic sees the true
dock-frame state and hidden physics.
"""
from __future__ import annotations

import math

import numpy as np

from asym_dock.scene import quat_to_yaw
from fixed_env import AsymDockEnv as FixedEnv
from routes.ppo.state_env import TeacherEnv, privileged_extra, teacher_obs
from submission.residual_common import combine, obs_vector, rot, wrap
from submission.dock_controller import make_controller


class ResidualEnv(TeacherEnv):
    def __init__(self, noise: float = 1.0, residual_penalty: float = 0.05, controller: str = "v1", **kw) -> None:
        kw.setdefault("reward_version", 5)
        self.controller_name = controller
        super().__init__(**kw)
        self.noise = noise
        self.residual_penalty = residual_penalty

    # ----- estimates ------------------------------------------------------
    def _true_poses(self):
        adr = self._target_qpos_adr
        b = self.data.qpos[adr : adr + 2].copy()
        byaw = quat_to_yaw(self.data.qpos[adr + 3 : adr + 7])
        return b, byaw

    def _estimate_block(self):
        b, byaw = self._true_poses()
        r = self.np_random
        s = self.noise * self.ep_scale
        pos_n = r.normal(0, 0.008 * s, 2) + self.block_bias
        yaw_n = r.normal(0, math.radians(3.0) * s) + self.block_yaw_bias
        if r.random() < 0.03 * self.noise:  # occasional outlier
            pos_n += r.normal(0, 0.03, 2)
            yaw_n += r.normal(0, math.radians(15))
        return b + pos_n, wrap(byaw + yaw_n)

    def _refresh(self):
        """New block estimate, controller command and actor observation for the current state."""
        self.prev_est = self.est
        self.est = self._estimate_block()
        bxy, byaw = self.est
        rel = rot(-self.dock_est[2]) @ (bxy - self.dock_est[:2])
        self.zone_est = bool(np.linalg.norm(rel) <= 0.025 and abs(wrap(byaw - self.dock_est[2])) <= math.radians(12))
        ee = np.array([self.data.qpos[self._ee_x_qpos], self.data.qpos[self._ee_y_qpos]])
        eev = np.array([self.data.qvel[self._ee_x_dof], self.data.qvel[self._ee_y_dof]])
        self.ctrl_a = np.asarray(self.ctrl.act(bxy, ee, self.dock_est[:2].copy(), byaw, float(self.dock_est[2]),
                                               self.zone_est), dtype=np.float64)
        return obs_vector(bxy, byaw, self.prev_est[0], self.prev_est[1], self.dock_est[:2], float(self.dock_est[2]),
                          ee, eev, self.ctrl_a, self.prev_world, self._step_count, self.ctrl.pushing,
                          self.ctrl.staged, self.zone_est)

    def priv(self) -> np.ndarray:
        return np.concatenate([privileged_extra(self), teacher_obs(self, np.zeros(2))])

    # ----- reward potentials: mouth-aware block distance only -------------------
    def _potentials(self):
        return self._route()[0], 0.0

    # ----- gym API --------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        r = self.np_random
        self.ep_scale = float(r.uniform(0.5, 1.5))
        self.dock_est = np.r_[self.target_pos + r.normal(0, 0.005 * self.noise, 2),
                              wrap(self.target_yaw + r.normal(0, math.radians(2.0) * self.noise))]
        self.block_bias = r.normal(0, 0.003 * self.noise, 2)
        self.block_yaw_bias = r.normal(0, math.radians(1.0) * self.noise)
        self.ctrl = make_controller(self.controller_name)
        self.prev_world = np.zeros(2)
        self.est = self._estimate_block()
        return self._refresh(), {}

    def step(self, delta):
        delta = np.clip(np.asarray(delta, dtype=np.float64), -1.0, 1.0)
        a = combine(self.ctrl_a, delta, float(self.dock_est[2]), self.zone_est)
        _, _, terminated, truncated, info = FixedEnv.step(self, a)
        kp, _ = self._potentials()
        r = 30.0 * (self._kp - kp)
        r += 0.3 * float(info["in_dock_zone"]) + 0.5 * float(info["settled_now"])
        if info["in_dock_zone"]:
            r += 1.0 * math.exp(-info["ee_speed"] / 0.05) * math.exp(-info["block_lin_speed"] / 0.03)
        r -= self.residual_penalty * float(delta @ delta)
        if info["true_success"]:
            r += 20.0 + 1.8 * (self.max_steps - self._step_count)
        self._kp = kp
        self.prev_world = a
        out = {"success": bool(info["true_success"]), "near": self.is_near_start,
               "zone": bool(info["in_dock_zone"]), "kp": info["centroid_err"]}
        return self._refresh(), float(r), bool(terminated), bool(truncated), out
