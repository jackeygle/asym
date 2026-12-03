"""Evaluation entry point: load_policy(checkpoint_dir) -> object with reset() and act(rgb, proprio).

The policy (submission/pose_residual.py) uses only the RGB frame (128x128x3 uint8) and
proprio (x, y, vx, vy); it imports NumPy and PyTorch only.
"""
from __future__ import annotations

from pathlib import Path

import torch

from submission.pose_residual import PoseResidualPolicy, from_state


def load_policy(checkpoint_dir: str) -> PoseResidualPolicy:
    path = Path(checkpoint_dir)
    if path.is_dir():
        path = path / "policy.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") != "pose_residual_v1":
        raise ValueError(f"Unexpected checkpoint format: {state.get('format')!r}")
    return from_state(state)
