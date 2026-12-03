"""Deployed policy: RGB pose CNN -> geometric docking controller (preset v7) -> + learned residual.

The pose CNN is submission/pose_net.py, the controller submission/dock_controller.py. A small MLP (trained with PPO in
simulation, with pose noise matching the CNN's errors, routes/residual/) adds a bounded correction
to the controller command (submission/residual_common.py: combine). Inputs: rgb and proprio only.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from submission.dock_controller import PRESET_V7, GeometricController
from submission.pose_net import PoseCNN, inference_device
from submission.residual_common import combine, obs_vector, rot, wrap


def mlp(i: int, sizes: list[int], o: int) -> nn.Sequential:
    layers, d = [], i
    for h in sizes:
        layers += [nn.Linear(d, h), nn.ELU()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, obs_dim: int, hidden=(256, 256, 256), state_std: bool = False) -> None:
        super().__init__()
        self.state_std = state_std
        self.mu = mlp(obs_dim, list(hidden), 4 if state_std else 2)
        self.log_std = nn.Parameter(torch.full((2,), -0.5))

    @torch.no_grad()
    def act_det(self, obs: np.ndarray) -> np.ndarray:
        out = self.mu(torch.as_tensor(obs, dtype=torch.float32))[:, :2]
        return np.clip(out.numpy(), -1, 1)


class PoseResidualPolicy:
    def __init__(self, net: PoseCNN, actor: Actor, dock_frames: int = 5, controller_kw: dict | None = None) -> None:
        self.device = inference_device()
        self.net = net.to(self.device).eval()
        self.actor = actor.eval()
        self.dock_frames = dock_frames
        self.controller_kw = controller_kw or PRESET_V7
        self.reset()

    def reset(self) -> None:
        self.ctrl = GeometricController(**self.controller_kw)
        self.dock_obs: list[np.ndarray] = []
        self.prev = None
        self.prev_world = np.zeros(2)
        self.t = 0

    @torch.no_grad()
    def act(self, rgb: np.ndarray, proprio: np.ndarray) -> np.ndarray:
        p = self.net.read(rgb, proprio)
        if len(self.dock_obs) < self.dock_frames:
            self.dock_obs.append(p[0])
        d = np.asarray(self.dock_obs)
        dock = d[:, :2].mean(0).astype(np.float64)
        dyaw = math.atan2(np.sin(d[:, 2]).mean(), np.cos(d[:, 2]).mean())
        bxy, byaw = p[1, :2].astype(np.float64), float(p[1, 2])
        if self.prev is None:
            self.prev = (bxy.copy(), byaw)
        rel = rot(-dyaw) @ (bxy - dock)
        zone = bool(np.linalg.norm(rel) <= 0.025 and abs(wrap(byaw - dyaw)) <= math.radians(12))
        ee = np.asarray(proprio[:2], np.float64)
        eev = np.asarray(proprio[2:4], np.float64)
        ctrl_a = np.asarray(self.ctrl.act(bxy, ee, dock.copy(), byaw, float(dyaw), zone), dtype=np.float64)
        obs = obs_vector(bxy, byaw, self.prev[0], self.prev[1], dock, float(dyaw), ee, eev, ctrl_a, self.prev_world,
                         self.t, self.ctrl.pushing, self.ctrl.staged, zone)
        delta = self.actor.act_det(obs[None])[0]
        a = combine(ctrl_a, delta, float(dyaw), zone)
        self.prev = (bxy, byaw)
        self.prev_world = a
        self.t += 1
        return np.clip(np.asarray(a, dtype=np.float32), -1.0, 1.0)


def from_state(state: dict) -> PoseResidualPolicy:
    torch.set_num_threads(1)
    net = PoseCNN(state.get("arch", "small"))
    net.load_state_dict(state["pose_state"])
    actor = Actor(state["obs_dim"], state_std=bool(state["state_std"]))
    actor.load_state_dict(state["actor"])
    return PoseResidualPolicy(net, actor, int(state.get("dock_frames", 5)), state.get("controller_kw"))
