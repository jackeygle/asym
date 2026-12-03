from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from asym_dock.scene import (
    ARENA_HALF,
    BLOCK_BOUNDING_RADIUS,
    BLOCK_NOMINAL_INERTIA,
    BLOCK_NOMINAL_MASS,
    DISTRACTOR_BOUNDING_RADIUS,
    DOCK_BOUNDING_RADIUS,
    HEAVY_DISTRACTOR_MASS,
    LIGHT_DISTRACTOR_MASS,
    PIN_LAG_TAU,
    PIN_LIMIT,
    PIN_MAX_SPEED,
    PIN_RADIUS,
    SIM_DT,
    SPAWN_WALL_MARGIN,
    SUBSTEPS,
    block_outer_corners,
    build_scene_xml,
    dock_outer_corners,
    quat_to_yaw,
    wrap_angle,
    yaw_to_quat,
)

SUCCESS_CENTROID_TOL = 0.025
SUCCESS_YAW_TOL = math.radians(12.0)
SUCCESS_LIN_SPEED_TOL = 0.02
SUCCESS_ANG_SPEED_TOL = 0.12
SUCCESS_EE_SPEED_TOL = 0.04
SUCCESS_SETTLE_STEPS = 10


class AsymDockEnv(gym.Env[dict[str, np.ndarray], np.ndarray]):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        domain_rand: bool = True,
        max_steps: int = 200,
        render_size: int = 128,
        max_distractors: int = 2,
        enable_table_texture: bool = False,
    ) -> None:
        super().__init__()
        self.domain_rand = domain_rand
        self.max_steps = max_steps
        self.render_size = render_size
        self.max_distractors = max_distractors

        xml = build_scene_xml(
            max_distractors=max_distractors,
            enable_table_texture=enable_table_texture,
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self._renderer: mujoco.Renderer | None = None

        self.observation_space = spaces.Dict(
            {
                "rgb": spaces.Box(0, 255, shape=(render_size, render_size, 3), dtype=np.uint8),
                "proprio": spaces.Box(-np.inf, np.inf, shape=(4,), dtype=np.float32),
            }
        )
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

        self._dock_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "dock")
        self._dock_mocap_id = int(self.model.body_mocapid[self._dock_body_id])
        self._target_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target_block")
        self._target_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "target_joint")
        self._target_qpos_adr = int(self.model.jnt_qposadr[self._target_jnt_id])
        self._target_dof_adr = int(self.model.jnt_dofadr[self._target_jnt_id])

        self._ee_x_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_x")
        self._ee_y_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_y")
        self._ee_x_qpos = int(self.model.jnt_qposadr[self._ee_x_jnt_id])
        self._ee_y_qpos = int(self.model.jnt_qposadr[self._ee_y_jnt_id])
        self._ee_x_dof = int(self.model.jnt_dofadr[self._ee_x_jnt_id])
        self._ee_y_dof = int(self.model.jnt_dofadr[self._ee_y_jnt_id])

        self._ee_pin_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ee_pin")
        self._block_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "block_long"),
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "block_short"),
        ]
        self._block_stripe_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "block_stripe")
        self._table_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "tabletop")
        self._dock_wall_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("dock_back", "dock_bot", "dock_top")
        ]

        self._dist_body_ids: list[int] = []
        self._dist_qpos_adrs: list[int] = []
        self._dist_dof_adrs: list[int] = []
        self._dist_geom_ids: list[tuple[int, int]] = []
        for i in range(max_distractors):
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"distractor_{i}")
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"dist_{i}_joint")
            ga = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"dist_{i}_a")
            gb = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"dist_{i}_b")
            self._dist_body_ids.append(bid)
            self._dist_qpos_adrs.append(int(self.model.jnt_qposadr[jid]))
            self._dist_dof_adrs.append(int(self.model.jnt_dofadr[jid]))
            self._dist_geom_ids.append((ga, gb))

        self.target_pos = np.zeros(2, dtype=np.float64)
        self.target_yaw = 0.0
        self.mu = 0.40
        self.com_offset = 0.0
        self.block_mass = BLOCK_NOMINAL_MASS
        self.active_distractors = 0
        self.distractor_masses: list[float] = []

        self._step_count = 0
        self._settled_steps = 0
        self._ever_in_zone = False
        self._v_cmd = np.zeros(2, dtype=np.float64)
        self._lag_alpha = 1.0 - math.exp(-SIM_DT / PIN_LAG_TAU)

    def _ensure_renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.render_size, width=self.render_size)
        return self._renderer

    def _sample_episode_params(self, rng: np.random.Generator) -> dict[str, Any]:
        if not self.domain_rand:
            return {
                "mu": 0.40,
                "com_offset": 0.0,
                "block_mass": BLOCK_NOMINAL_MASS,
                "yaw_range": (-math.pi / 3.0, math.pi / 3.0),
                "n_distractors": 0,
                "table_rgb": np.array([0.74, 0.73, 0.70], dtype=np.float64),
                "block_rgb": np.array([0.82, 0.24, 0.18], dtype=np.float64),
                "dock_rgb": np.array([0.14, 0.44, 0.36], dtype=np.float64),
                "dist_rgbs": [np.array([0.46, 0.50, 0.56], dtype=np.float64) for _ in range(self.max_distractors)],
            }

        table_base = np.array([0.74, 0.73, 0.70], dtype=np.float64)
        block_base = np.array([0.82, 0.24, 0.18], dtype=np.float64)
        dock_base = np.array([0.14, 0.44, 0.36], dtype=np.float64)
        dist_base = np.array([0.47, 0.50, 0.54], dtype=np.float64)
        return {
            "mu": float(rng.uniform(0.22, 0.58)),
            "com_offset": float(rng.uniform(-0.035, 0.035)),
            "block_mass": BLOCK_NOMINAL_MASS,
            "yaw_range": (-math.pi, math.pi),
            "n_distractors": int(rng.integers(1, min(2, self.max_distractors) + 1)),
            "table_rgb": np.clip(table_base + rng.uniform(-0.04, 0.04, size=3), 0.62, 0.84),
            "block_rgb": np.clip(block_base + rng.uniform(-0.05, 0.05, size=3), 0.10, 0.92),
            "dock_rgb": np.clip(dock_base + rng.uniform(-0.04, 0.04, size=3), 0.08, 0.60),
            "dist_rgbs": [
                np.clip(dist_base + rng.uniform(-0.05, 0.05, size=3), 0.35, 0.65)
                for _ in range(self.max_distractors)
            ],
        }

    def _apply_visuals(self, params: dict[str, Any], rng: np.random.Generator) -> None:
        self.model.geom_rgba[self._table_geom_id, :3] = params["table_rgb"]
        for gid in self._block_geom_ids:
            self.model.geom_rgba[gid, :3] = params["block_rgb"]
        for gid in self._dock_wall_geom_ids:
            self.model.geom_rgba[gid, :3] = params["dock_rgb"]
        for i, (ga, gb) in enumerate(self._dist_geom_ids):
            rgb = params["dist_rgbs"][i]
            self.model.geom_rgba[ga, :3] = rgb
            self.model.geom_rgba[gb, :3] = rgb

    def _sample_layout(self, rng: np.random.Generator, yaw_range: tuple[float, float], n_distractors: int) -> dict[str, Any]:
        max_center = ARENA_HALF - SPAWN_WALL_MARGIN  # 0.20 m (>= 0.12 m from walls)
        dock_wall_limit = ARENA_HALF - 0.055  # 0.265 m so dock walls stay >= 5.5 cm from arena walls
        tail_pin_limit = PIN_LIMIT - 0.010  # 0.285 m so block + pin fit cleanly in front of open mouth

        tyaw = float(rng.uniform(yaw_range[0], yaw_range[1]))
        u_mouth = np.array([math.cos(tyaw), math.sin(tyaw)], dtype=np.float64)

        tx, ty = 0.0, 0.0
        dock_xy_lim = 0.17 if self.domain_rand else 0.07
        for _ in range(400):
            cand_x = float(rng.uniform(-dock_xy_lim, dock_xy_lim))
            cand_y = float(rng.uniform(-dock_xy_lim, dock_xy_lim))
            corners = dock_outer_corners(cand_x, cand_y, tyaw)
            if np.max(np.abs(corners)) > dock_wall_limit:
                continue
            pin_tail_pt = np.array([cand_x, cand_y]) + 0.290 * u_mouth
            if np.max(np.abs(pin_tail_pt)) > tail_pin_limit:
                continue
            tx, ty = cand_x, cand_y
            break
        else:
            tx = float(-0.08 * u_mouth[0])
            ty = float(-0.08 * u_mouth[1])

        dock_pos = np.array([tx, ty], dtype=np.float64)
        v_mouth = np.array([-math.sin(tyaw), math.cos(tyaw)], dtype=np.float64)

        byaw = float(rng.uniform(yaw_range[0], yaw_range[1])) if self.domain_rand else wrap_angle(tyaw + float(rng.uniform(-0.35, 0.35)))
        bx, by = 0.0, 0.0
        for _ in range(400):
            if self.domain_rand:
                cand_x = float(rng.uniform(-max_center, max_center))
                cand_y = float(rng.uniform(-max_center, max_center))
            else:
                rx = float(rng.uniform(0.13, 0.21))
                ry = float(rng.uniform(-0.09, 0.09))
                cand = dock_pos + rx * u_mouth + ry * v_mouth
                cand_x, cand_y = float(cand[0]), float(cand[1])
                if abs(cand_x) > max_center or abs(cand_y) > max_center:
                    continue
            corners = block_outer_corners(cand_x, cand_y, byaw)
            if np.max(np.abs(corners)) > ARENA_HALF - 0.03:
                continue
            dist_dock = math.hypot(cand_x - tx, cand_y - ty)
            if dist_dock < DOCK_BOUNDING_RADIUS + BLOCK_BOUNDING_RADIUS + 0.015:
                continue
            bx, by = cand_x, cand_y
            break
        else:
            fallback = dock_pos + 0.22 * u_mouth
            fallback = np.clip(fallback, -0.18, 0.18)
            bx, by = float(fallback[0]), float(fallback[1])

        block_pos = np.array([bx, by], dtype=np.float64)

        # Identical EE start distribution across ID and OOD splits
        ee_x, ee_y = 0.0, 0.0
        for _ in range(400):
            if self.domain_rand:
                cand_x = float(rng.uniform(-0.24, 0.24))
                cand_y = float(rng.uniform(-0.24, 0.24))
            else:
                cand = block_pos + float(rng.uniform(0.11, 0.16)) * u_mouth + float(rng.uniform(-0.10, 0.10)) * v_mouth
                cand_x, cand_y = float(cand[0]), float(cand[1])
                if abs(cand_x) > 0.27 or abs(cand_y) > 0.27:
                    continue
            if math.hypot(cand_x - tx, cand_y - ty) < DOCK_BOUNDING_RADIUS + PIN_RADIUS + 0.020:
                continue
            if math.hypot(cand_x - bx, cand_y - by) < BLOCK_BOUNDING_RADIUS + PIN_RADIUS + 0.015:
                continue
            ee_x, ee_y = cand_x, cand_y
            break
        else:
            ee_x, ee_y = -0.24, -0.24

        ee_pos = np.array([ee_x, ee_y], dtype=np.float64)
        mouth_corridor_center = dock_pos + 0.165 * u_mouth

        distractors: list[tuple[float, float, float, float]] = []
        for _ in range(n_distractors):
            is_heavy = bool(rng.random() < 0.5)
            mass = HEAVY_DISTRACTOR_MASS if is_heavy else LIGHT_DISTRACTOR_MASS
            placed = False
            for _ in range(400):
                dx = float(rng.uniform(-0.22, 0.22))
                dy = float(rng.uniform(-0.22, 0.22))
                dyaw = float(rng.uniform(-math.pi, math.pi))
                dpos = np.array([dx, dy], dtype=np.float64)
                if np.linalg.norm(dpos - dock_pos) < DOCK_BOUNDING_RADIUS + DISTRACTOR_BOUNDING_RADIUS + 0.025:
                    continue
                if np.linalg.norm(dpos - block_pos) < BLOCK_BOUNDING_RADIUS + DISTRACTOR_BOUNDING_RADIUS + 0.025:
                    continue
                if np.linalg.norm(dpos - ee_pos) < PIN_RADIUS + DISTRACTOR_BOUNDING_RADIUS + 0.025:
                    continue
                # Keep heavy distractors clear of the direct mouth staging corridor so every seed is solvable
                mouth_margin = 0.155 if is_heavy else 0.075
                if np.linalg.norm(dpos - mouth_corridor_center) < mouth_margin:
                    continue
                if any(
                    math.hypot(dx - ox, dy - oy) < 2.0 * DISTRACTOR_BOUNDING_RADIUS + 0.025
                    for ox, oy, _, _ in distractors
                ):
                    continue
                distractors.append((dx, dy, dyaw, mass))
                placed = True
                break
            if not placed:
                break

        return {
            "dock_pos": dock_pos,
            "dock_yaw": tyaw,
            "block_pos": block_pos,
            "block_yaw": byaw,
            "ee_pos": ee_pos,
            "distractors": distractors,
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        rng = self.np_random

        mujoco.mj_resetData(self.model, self.data)
        self._step_count = 0
        self._settled_steps = 0
        self._ever_in_zone = False
        self._v_cmd[:] = 0.0

        params = self._sample_episode_params(rng)
        self.mu = params["mu"]
        self.com_offset = params["com_offset"]
        self.block_mass = params["block_mass"]

        # Update target block friction, mass, inertia, and hidden CoM offset
        for gid in self._block_geom_ids:
            self.model.geom_friction[gid, 0] = self.mu
        mass_scale = self.block_mass / BLOCK_NOMINAL_MASS
        self.model.body_mass[self._target_body_id] = self.block_mass
        self.model.body_inertia[self._target_body_id] = BLOCK_NOMINAL_INERTIA * mass_scale
        self.model.body_ipos[self._target_body_id] = np.array([self.com_offset, 0.0, 0.015], dtype=np.float64)

        self._apply_visuals(params, rng)

        layout = self._sample_layout(rng, params["yaw_range"], params["n_distractors"])
        self.target_pos = layout["dock_pos"]
        self.target_yaw = layout["dock_yaw"]

        # Set distractor masses before mj_setConst so inertia/subtreemass update cleanly
        placed_dists = layout["distractors"]
        self.active_distractors = len(placed_dists)
        self.distractor_masses = []
        for i in range(self.max_distractors):
            bid = self._dist_body_ids[i]
            if i < len(placed_dists):
                dmass = placed_dists[i][3]
                dscale = dmass / LIGHT_DISTRACTOR_MASS
                self.model.body_mass[bid] = dmass
                self.model.body_inertia[bid] = np.array([0.00020, 0.00025, 0.00038]) * dscale
                self.distractor_masses.append(dmass)
            else:
                self.model.body_mass[bid] = LIGHT_DISTRACTOR_MASS
                self.model.body_inertia[bid] = np.array([0.00020, 0.00025, 0.00038])

        mujoco.mj_setConst(self.model, self.data)
        mujoco.mj_resetData(self.model, self.data)

        # Place U-dock mocap body
        self.data.mocap_pos[self._dock_mocap_id] = np.array([self.target_pos[0], self.target_pos[1], 0.0])
        self.data.mocap_quat[self._dock_mocap_id] = yaw_to_quat(self.target_yaw)

        # Place target L-block
        bpos = layout["block_pos"]
        bquat = yaw_to_quat(layout["block_yaw"])
        adr = self._target_qpos_adr
        self.data.qpos[adr : adr + 3] = [bpos[0], bpos[1], 0.0]
        self.data.qpos[adr + 3 : adr + 7] = bquat

        # Place EE push-pin
        epos = layout["ee_pos"]
        self.data.qpos[self._ee_x_qpos] = epos[0]
        self.data.qpos[self._ee_y_qpos] = epos[1]

        # Place active distractors and park unused ones on off-arena shelves
        for i in range(self.max_distractors):
            qadr = self._dist_qpos_adrs[i]
            if i < len(placed_dists):
                dx, dy, dyaw, _ = placed_dists[i]
                self.data.qpos[qadr : qadr + 3] = [dx, dy, 0.0]
                self.data.qpos[qadr + 3 : qadr + 7] = yaw_to_quat(dyaw)
            else:
                self.data.qpos[qadr : qadr + 3] = [4.0 + 0.6 * i, 4.0, 0.0]
                self.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]

        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        obs = self._get_obs()
        info = self._get_info()
        return obs, info

    def _ee_block_in_contact(self) -> bool:
        for i in range(int(self.data.ncon)):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 == self._ee_pin_geom_id and g2 in self._block_geom_ids) or (
                g2 == self._ee_pin_geom_id and g1 in self._block_geom_ids
            ):
                return True
        return False

    def _block_state(self) -> tuple[np.ndarray, float, float, float]:
        adr = self._target_qpos_adr
        dadr = self._target_dof_adr
        pos = self.data.qpos[adr : adr + 2].copy()
        yaw = quat_to_yaw(self.data.qpos[adr + 3 : adr + 7])
        lin_speed = float(math.hypot(self.data.qvel[dadr], self.data.qvel[dadr + 1]))
        ang_speed = float(self.data.qvel[dadr + 5])
        return pos, yaw, lin_speed, ang_speed

    def _ee_state(self) -> tuple[np.ndarray, np.ndarray]:
        pos = np.array([self.data.qpos[self._ee_x_qpos], self.data.qpos[self._ee_y_qpos]], dtype=np.float64)
        vel = np.array([self.data.qvel[self._ee_x_dof], self.data.qvel[self._ee_y_dof]], dtype=np.float64)
        return pos, vel

    def _get_obs(self) -> dict[str, np.ndarray]:
        ee_pos, ee_vel = self._ee_state()
        proprio = np.array([ee_pos[0], ee_pos[1], ee_vel[0], ee_vel[1]], dtype=np.float32)
        rgb = self.render()
        return {"rgb": rgb, "proprio": proprio}

    def _get_info(self) -> dict[str, Any]:
        bpos, byaw, blin, bang = self._block_state()
        epos, evel = self._ee_state()
        centroid_err = float(np.linalg.norm(bpos - self.target_pos))
        wrapped_yaw_err = abs(wrap_angle(byaw - self.target_yaw))
        ee_speed = float(np.linalg.norm(evel))
        in_zone = centroid_err <= SUCCESS_CENTROID_TOL and wrapped_yaw_err <= SUCCESS_YAW_TOL
        settled_now = (
            in_zone
            and blin <= SUCCESS_LIN_SPEED_TOL
            and abs(bang) <= SUCCESS_ANG_SPEED_TOL
            and ee_speed <= SUCCESS_EE_SPEED_TOL
        )
        return {
            "centroid_err": centroid_err,
            "yaw_err": wrapped_yaw_err,
            "block_lin_speed": blin,
            "block_ang_speed": bang,
            "ee_speed": ee_speed,
            "in_dock_zone": in_zone,
            "ever_in_zone": self._ever_in_zone,
            "settled_now": settled_now,
            "settled_steps": self._settled_steps,
            "true_success": self._settled_steps >= SUCCESS_SETTLE_STEPS,
            "step": self._step_count,
            "block_pos": bpos,
            "block_yaw": byaw,
            "target_pos": self.target_pos.copy(),
            "target_yaw": self.target_yaw,
            "mu": self.mu,
            "com_offset": self.com_offset,
            "block_mass": self.block_mass,
            "n_distractors": self.active_distractors,
            "distractor_masses": list(self.distractor_masses),
            "ee_pos": epos,
        }

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        v_target = act * PIN_MAX_SPEED

        for _ in range(SUBSTEPS):
            self._v_cmd += self._lag_alpha * (v_target - self._v_cmd)
            self.data.ctrl[0] = self._v_cmd[0]
            self.data.ctrl[1] = self._v_cmd[1]
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1

        bpos, byaw, blin, bang = self._block_state()
        epos, evel = self._ee_state()
        centroid_err = float(np.linalg.norm(bpos - self.target_pos))
        wrapped_yaw_err = abs(wrap_angle(byaw - self.target_yaw))
        ee_speed = float(np.linalg.norm(evel))
        ee_to_block = float(np.linalg.norm(epos - bpos))
        in_contact = self._ee_block_in_contact()

        in_zone = centroid_err <= SUCCESS_CENTROID_TOL and wrapped_yaw_err <= SUCCESS_YAW_TOL
        if in_zone:
            self._ever_in_zone = True

        settled_now = (
            in_zone
            and blin <= SUCCESS_LIN_SPEED_TOL
            and abs(bang) <= SUCCESS_ANG_SPEED_TOL
            and ee_speed <= SUCCESS_EE_SPEED_TOL
        )
        if settled_now:
            self._settled_steps += 1
        else:
            self._settled_steps = 0

        success = self._settled_steps >= SUCCESS_SETTLE_STEPS

        raw_yaw_err = abs(byaw - self.target_yaw)
        reward = -0.5 * centroid_err - 0.15 * raw_yaw_err - 0.10 * ee_to_block
        if in_contact:
            reward += 0.35
        if success:
            reward += 10.0

        terminated = success or (self._step_count >= self.max_steps)
        truncated = False

        obs = self._get_obs()
        info = self._get_info()
        info["in_contact"] = in_contact
        return obs, float(reward), bool(terminated), bool(truncated), info

    def render(self) -> np.ndarray:
        renderer = self._ensure_renderer()
        renderer.update_scene(self.data, camera="overhead")
        return renderer.render().copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def make_env(domain_rand: bool = False, max_steps: int = 200) -> AsymDockEnv:
    return AsymDockEnv(domain_rand=domain_rand, max_steps=max_steps)
