"""Audited docking environment. The starter provides the scene and physics stepping."""
import math

import numpy as np

from asym_dock.env import AsymDockEnv as StarterEnv
from asym_dock.scene import (
    ARENA_HALF, DOCK_OUTER_X_MAX, PIN_LIMIT, PIN_RADIUS, SPAWN_WALL_MARGIN,
    block_outer_corners, dock_outer_corners, wrap_angle,
)


class AsymDockEnv(StarterEnv):
    def _sample_layout(self, rng, yaw_range, n_distractors):
        if self.domain_rand:
            return super()._sample_layout(rng, yaw_range, n_distractors)

        # Sample a whole nominal scene together. If the pin won't fit, resample
        # the scene instead of placing it at a fixed point across the table.
        for _ in range(4096):
            dock_yaw = float(rng.uniform(*yaw_range))
            forward = np.array([math.cos(dock_yaw), math.sin(dock_yaw)])
            lateral = np.array([-forward[1], forward[0]])
            dock = rng.uniform(-0.07, 0.07, size=2)
            if np.abs(dock_outer_corners(*dock, dock_yaw)).max() > ARENA_HALF - 0.055:
                continue
            if np.abs(dock + 0.290 * forward).max() > PIN_LIMIT - 0.010:
                continue

            block_yaw = wrap_angle(dock_yaw + float(rng.uniform(-0.35, 0.35)))
            block = dock + rng.uniform(0.13, 0.21) * forward + rng.uniform(-0.09, 0.09) * lateral
            corners = block_outer_corners(*block, block_yaw)
            if np.abs(block).max() > ARENA_HALF - SPAWN_WALL_MARGIN:
                continue
            if np.abs(corners).max() > ARENA_HALF - 0.03:
                continue

            # Put the entire rotated block beyond the dock mouth, and the pin
            # beyond the block. Separation along this axis guarantees clearance.
            extent = (corners - dock) @ forward
            if extent.min() < DOCK_OUTER_X_MAX + 0.015:
                continue
            pin = block + rng.uniform(0.11, 0.16) * forward + rng.uniform(-0.10, 0.10) * lateral
            if np.abs(pin).max() > 0.27:
                continue
            if (pin - dock) @ forward < extent.max() + PIN_RADIUS + 0.015:
                continue
            return dict(dock_pos=dock, dock_yaw=dock_yaw, block_pos=block,
                        block_yaw=block_yaw, ee_pos=pin, distractors=[])
        raise RuntimeError("Could not sample a nominal layout with the required clearance")

    def step(self, action):
        obs, _, _, _, info = super().step(action)
        pin_distance = np.linalg.norm(info["ee_pos"] - info["block_pos"])
        success = bool(info["true_success"])
        reward = (
            -0.5 * info["centroid_err"]
            - 0.15 * info["yaw_err"]  # shortest angular distance in radians
            - 0.10 * pin_distance
            + 10.0 * success
        )
        truncated = info["step"] >= self.max_steps and not success
        return obs, float(reward), success, truncated, info


def make_env(domain_rand: bool = False, max_steps: int = 200, *, max_distractors: int = 2) -> AsymDockEnv:
    return AsymDockEnv(domain_rand=domain_rand, max_steps=max_steps, max_distractors=max_distractors)
