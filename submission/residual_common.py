"""Shared by training and deployment (NumPy only): the residual actor observation and
how the residual is combined with the geometric controller's command."""
from __future__ import annotations

import math

import numpy as np

ALPHA = 0.6        # residual authority (action units) away from the dock
ZONE_ALPHA = 0.15  # residual authority while the pose gate says "docked" (keeps the pin able to settle)


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def rot(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def obs_vector(block_xy, block_yaw, prev_block_xy, prev_block_yaw, dock_xy, dock_yaw, pin_xy, pin_vel,
               ctrl_world, prev_world, t: int, pushing: bool, staged: bool, zone: bool) -> np.ndarray:
    """Everything here is available at test time from the pose estimator, proprio and the controller."""
    Rt = rot(-dock_yaw)
    rel = Rt @ (np.asarray(block_xy) - dock_xy)
    prel = Rt @ (np.asarray(prev_block_xy) - dock_xy)
    ryaw = wrap(block_yaw - dock_yaw)
    dyaw_step = wrap(block_yaw - prev_block_yaw)
    pin_d = Rt @ (np.asarray(pin_xy) - dock_xy)
    pin_b = rot(-block_yaw) @ (np.asarray(pin_xy) - block_xy)
    parts = [
        rel / 0.3, [math.sin(ryaw), math.cos(ryaw)],
        (rel - prel) / 0.03, [dyaw_step / 0.2],
        pin_d / 0.3, Rt @ np.asarray(pin_vel) / 0.65, pin_b / 0.3,
        np.asarray(dock_xy) / 0.3, [math.cos(dock_yaw), math.sin(dock_yaw)], np.asarray(pin_xy) / 0.3,
        Rt @ np.asarray(ctrl_world), Rt @ np.asarray(prev_world),
        [t / 200.0, float(pushing), float(staged), float(zone)],
    ]
    return np.concatenate([np.asarray(p, dtype=np.float64).ravel() for p in parts]).astype(np.float32)


OBS_DIM = 27


def combine(ctrl_world: np.ndarray, delta_dock: np.ndarray, dock_yaw: float, zone: bool) -> np.ndarray:
    d = np.clip(np.asarray(delta_dock, dtype=np.float64), -1.0, 1.0)
    alpha = ZONE_ALPHA if zone else ALPHA
    return np.clip(np.asarray(ctrl_world, dtype=np.float64) + alpha * (rot(dock_yaw) @ d), -1.0, 1.0)
