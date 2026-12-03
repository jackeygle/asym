"""Render-free privileged training environment for the PPO teacher.

The teacher observation is expressed in the dock frame, so the full dock
orientation range collapses to a single canonical pose. The same
``teacher_obs`` function is used later on render-enabled environments to label
student data, so the teacher never depends on how the scene was rendered.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from asym_dock.scene import (
    BLOCK_NOMINAL_MASS,
    BLOCK_X_MAX,
    BLOCK_X_MIN,
    BLOCK_Y_MAX,
    BLOCK_Y_MIN,
    HEAVY_DISTRACTOR_MASS,
    PIN_MAX_SPEED,
    quat_to_yaw,
    wrap_angle,
)
from fixed_env import AsymDockEnv as FixedEnv

MAX_DIST = 4  # distractor slots; the public XML reserves 2, the OOD split adds more
POS_SCALE = 0.3
VEL_SCALE = PIN_MAX_SPEED

# Three non-collinear points on the L block (local frame). Their mean distance to
# the same points on the target pose measures position and orientation together.
KEYPOINTS = np.array(
    [[BLOCK_X_MIN, BLOCK_Y_MIN], [BLOCK_X_MAX, BLOCK_Y_MIN], [BLOCK_X_MIN, BLOCK_Y_MAX]],
    dtype=np.float64,
)


def _rot(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def keypoint_error(env) -> float:
    adr = env._target_qpos_adr
    bpos = env.data.qpos[adr : adr + 2]
    byaw = quat_to_yaw(env.data.qpos[adr + 3 : adr + 7])
    cur = KEYPOINTS @ _rot(byaw).T + bpos
    tgt = KEYPOINTS @ _rot(env.target_yaw).T + env.target_pos
    return float(np.linalg.norm(cur - tgt, axis=1).mean())


def teacher_obs(env, prev_action_dock: np.ndarray) -> np.ndarray:
    """Dock-frame state vector. Excludes friction, mass, CoM and distractor mass."""
    d = env.data
    R = _rot(-env.target_yaw)  # world -> dock
    dock = env.target_pos
    adr, dadr = env._target_qpos_adr, env._target_dof_adr
    bpos = d.qpos[adr : adr + 2]
    byaw = quat_to_yaw(d.qpos[adr + 3 : adr + 7])
    rel_yaw = wrap_angle(byaw - env.target_yaw)
    bvel = d.qvel[dadr : dadr + 2]
    bang = d.qvel[dadr + 5]
    ee = np.array([d.qpos[env._ee_x_qpos], d.qpos[env._ee_y_qpos]])
    eev = np.array([d.qvel[env._ee_x_dof], d.qvel[env._ee_y_dof]])

    b_d = R @ (bpos - dock)
    e_d = R @ (ee - dock)
    # pin position in the block frame tells which face it touches
    e_b = _rot(-byaw) @ (ee - bpos)
    parts = [
        b_d / POS_SCALE,
        [math.sin(rel_yaw), math.cos(rel_yaw)],
        R @ bvel / VEL_SCALE,
        [bang / 3.0],
        e_d / POS_SCALE,
        R @ eev / VEL_SCALE,
        e_b / POS_SCALE,
        # dock pose in the world locates the arena walls in the dock frame
        dock / POS_SCALE,
        [math.cos(env.target_yaw), math.sin(env.target_yaw)],
        ee / POS_SCALE,
        prev_action_dock,
        [env._step_count / env.max_steps],
    ]
    for i in range(MAX_DIST):
        if i < env.max_distractors and i < env.active_distractors:
            q = env._dist_qpos_adrs[i]
            p = R @ (d.qpos[q : q + 2] - dock)
            y = wrap_angle(quat_to_yaw(d.qpos[q + 3 : q + 7]) - env.target_yaw)
            parts.append([1.0, p[0] / POS_SCALE, p[1] / POS_SCALE, math.sin(y), math.cos(y)])
        else:
            parts.append([0.0, 0.0, 0.0, 0.0, 0.0])
    return np.concatenate([np.asarray(p, dtype=np.float64).ravel() for p in parts]).astype(np.float32)


def privileged_extra(env) -> np.ndarray:
    """Critic-only quantities that the camera cannot observe."""
    heavy = [
        float(env.distractor_masses[i] == HEAVY_DISTRACTOR_MASS) if i < len(env.distractor_masses) else 0.0
        for i in range(MAX_DIST)
    ]
    return np.array(
        [env.mu, env.com_offset / 0.05, env.block_mass / BLOCK_NOMINAL_MASS - 1.0, *heavy], dtype=np.float32
    )


def dock_to_world(env, a_dock: np.ndarray) -> np.ndarray:
    return np.clip(_rot(env.target_yaw) @ np.asarray(a_dock, dtype=np.float64), -1.0, 1.0)


class TeacherEnv(FixedEnv):
    """Fixed environment without rendering, wider physics and optional near-dock starts."""

    def __init__(self, wide_physics: bool = True, near_start_prob: float = 0.0, reward_version: int = 1,
                 noslip_iterations: int | None = None, **kw) -> None:
        kw.setdefault("max_distractors", MAX_DIST)
        super().__init__(domain_rand=True, **kw)
        if noslip_iterations is not None:  # training-only speed-up; evaluation keeps the starter solver
            self.model.opt.noslip_iterations = noslip_iterations
        self.wide_physics = wide_physics
        self.near_start_prob = near_start_prob
        self.reward_version = reward_version
        self.prev_a = np.zeros(2)
        self.is_near_start = False

    # ----- sampling -------------------------------------------------------
    def _sample_episode_params(self, rng):
        p = super()._sample_episode_params(rng)
        if self.wide_physics:
            p["mu"] = float(rng.uniform(0.15, 0.75))
            p["com_offset"] = float(rng.uniform(-0.05, 0.05))
            p["block_mass"] = float(rng.uniform(0.2, 0.6))
            p["n_distractors"] = int(rng.integers(0, self.max_distractors + 1))
        # otherwise keep the public ID draw untouched, so seeds match fixed_env exactly
        return p

    def _get_obs(self):
        return {}

    def _penetrating(self) -> bool:
        for i in range(int(self.data.ncon)):
            c = self.data.contact[i]
            if self._table_geom_id in (c.geom1, c.geom2):
                continue
            if c.dist < -1e-4:
                return True
        return False

    def _near_start(self, rng) -> bool:
        """Move block (and pin) next to the mouth. Used only as a training curriculum."""
        d = self.data
        adr = self._target_qpos_adr
        saved = d.qpos.copy()
        Rd = _rot(self.target_yaw)
        for _ in range(50):
            depth = rng.uniform(-0.01, 0.16)  # 0 = docked, >0 = outside along the mouth
            lat = rng.uniform(-0.03, 0.03) if depth < 0.05 else rng.uniform(-0.08, 0.08)
            ryaw = rng.uniform(-0.6, 0.6) if depth > 0.05 else rng.uniform(-0.25, 0.25)
            bp = self.target_pos + Rd @ np.array([depth, lat])
            if np.abs(bp).max() > 0.26:
                continue
            ang = rng.uniform(-math.pi, math.pi)
            ep = bp + rng.uniform(0.10, 0.16) * np.array([math.cos(ang), math.sin(ang)])
            if np.abs(ep).max() > 0.28:
                continue
            d.qpos[:] = saved
            d.qpos[adr : adr + 2] = bp
            yaw = self.target_yaw + ryaw
            d.qpos[adr + 3 : adr + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
            d.qpos[self._ee_x_qpos], d.qpos[self._ee_y_qpos] = ep
            d.qvel[:] = 0.0
            mujoco.mj_forward(self.model, d)
            if not self._penetrating():
                return True
        d.qpos[:] = saved
        mujoco.mj_forward(self.model, d)
        return False

    # ----- gym API --------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.prev_a = np.zeros(2)
        self.is_near_start = False
        if self.near_start_prob > 0 and self.np_random.random() < self.near_start_prob:
            self.is_near_start = self._near_start(self.np_random)
        self._kp, self._pin = self._potentials()
        return teacher_obs(self, self.prev_a), {}

    def _pin_gap(self) -> float:
        adr = self._target_qpos_adr
        ee = np.array([self.data.qpos[self._ee_x_qpos], self.data.qpos[self._ee_y_qpos]])
        return max(float(np.linalg.norm(ee - self.data.qpos[adr : adr + 2])) - 0.08, 0.0)

    STAGING = 0.20  # staging point on the mouth axis, metres outside the target centre

    def _route(self):
        """Mouth-aware block distance and the point the block should travel towards (world)."""
        adr = self._target_qpos_adr
        b = self.data.qpos[adr : adr + 2].copy()
        g = self.target_pos
        u = np.array([math.cos(self.target_yaw), math.sin(self.target_yaw)])
        v = np.array([-u[1], u[0]])
        bx, by = (b - g) @ u, (b - g) @ v
        kp = keypoint_error(self)
        if bx >= 0.12 or (bx > 0.0 and abs(by) < 0.04):
            return kp, g, b  # clear line into the pocket
        m = g + self.STAGING * u
        detour = np.linalg.norm(b - m) + self.STAGING - np.linalg.norm(b - g)
        return kp + detour, m, b

    def _push_gap(self) -> float:
        """Distance from the pin to the pushing spot behind the block, relative to where it must go."""
        _, tgt, b = self._route()
        d = tgt - b
        n = np.linalg.norm(d)
        spot = b - 0.10 * d / n if n > 1e-6 else b
        ee = np.array([self.data.qpos[self._ee_x_qpos], self.data.qpos[self._ee_y_qpos]])
        return float(np.linalg.norm(ee - spot))

    def _potentials(self) -> tuple[float, float]:
        if self.reward_version >= 4:
            return self._route()[0], self._push_gap()
        return keypoint_error(self), self._pin_gap()

    def step(self, a_dock):
        a_dock = np.clip(np.asarray(a_dock, dtype=np.float64), -1.0, 1.0)
        _, _, terminated, truncated, info = super().step(dock_to_world(self, a_dock))
        kp, pin = self._potentials()
        r = 30.0 * (self._kp - kp) + (5.0 if self.reward_version >= 4 else 3.0) * (self._pin - pin)
        r += 0.3 * float(info["in_dock_zone"]) + 0.5 * float(info["settled_now"])
        if self.reward_version >= 2 and info["in_dock_zone"]:
            # smooth version of the settle test: graded by pin and block speed
            r += 1.0 * math.exp(-info["ee_speed"] / 0.05) * math.exp(-info["block_lin_speed"] / 0.03)
        if info["true_success"]:
            r += 20.0
            if self.reward_version >= 3:
                # Success ends the episode. Pay out the most the per-step zone terms could
                # still have earned, so hovering in the zone without settling never beats finishing.
                r += 1.8 * (self.max_steps - self._step_count)
        self._kp, self._pin = kp, pin
        self.prev_a = a_dock
        info = {
            "success": bool(info["true_success"]),
            "near": self.is_near_start,
            "zone": bool(info["in_dock_zone"]),
            "kp": keypoint_error(self),
        }
        return teacher_obs(self, self.prev_a), float(r), bool(terminated), bool(truncated), info


PRIV_DIM = 3 + MAX_DIST


def obs_dim() -> int:
    env = TeacherEnv()
    o, _ = env.reset(seed=0)
    return int(o.shape[0])
