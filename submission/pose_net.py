"""Pose CNN: one RGB frame (+ CoordConv channels and the pin xy from proprio) -> world poses of
the dock and the block. Trained by routes/pose/train.py on frames rendered by routes/pose/data.py."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

POS = 0.1  # metres per output unit


class _Res(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1), nn.GroupNorm(8, c), nn.ELU(),
                               nn.Conv2d(c, c, 3, 1, 1), nn.GroupNorm(8, c))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.elu(x + self.f(x))


class PoseCNN(nn.Module):
    """RGB + pin xy -> (dock, block, block-relative-to-dock) poses, each (x, y, cos, sin)."""

    def __init__(self, arch: str = "small") -> None:
        super().__init__()
        act = nn.ELU
        self.arch = arch
        if arch == "res":
            self.enc = nn.Sequential(
                nn.Conv2d(5, 48, 5, 2, 2), nn.GroupNorm(8, 48), act(), _Res(48),
                nn.Conv2d(48, 96, 3, 2, 1), nn.GroupNorm(8, 96), act(), _Res(96),
                nn.Conv2d(96, 160, 3, 2, 1), nn.GroupNorm(8, 160), act(), _Res(160),
                nn.Conv2d(160, 192, 3, 2, 1), nn.GroupNorm(8, 192), act(), _Res(192),
                nn.Flatten(), nn.Linear(192 * 64, 512), act(),
            )
        else:
            self.enc = nn.Sequential(
                nn.Conv2d(5, 32, 5, 2, 2), nn.GroupNorm(8, 32), act(),
                nn.Conv2d(32, 64, 3, 1, 1), nn.GroupNorm(8, 64), act(),
                nn.Conv2d(64, 64, 3, 2, 1), nn.GroupNorm(8, 64), act(),
                nn.Conv2d(64, 128, 3, 1, 1), nn.GroupNorm(8, 128), act(),
                nn.Conv2d(128, 128, 3, 2, 1), nn.GroupNorm(8, 128), act(),
                nn.Conv2d(128, 128, 3, 2, 1), nn.GroupNorm(8, 128), act(),
                nn.Flatten(), nn.Linear(128 * 64, 512), act(),
            )
        self.head = nn.Sequential(nn.Linear(512 + 2, 256), act(), nn.Linear(256, 12))
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, 128), torch.linspace(-1, 1, 128), indexing="ij")
        self.register_buffer("coords", torch.stack([xs, ys])[None])

    def forward(self, img: torch.Tensor, pin_xy: torch.Tensor) -> torch.Tensor:
        x = torch.cat([img * 2 - 1, self.coords.expand(img.shape[0], -1, -1, -1)], 1)
        return self.head(torch.cat([self.enc(x), pin_xy / 0.3], -1))

    @staticmethod
    def decode(out: np.ndarray) -> np.ndarray:
        """(..., 12) -> (..., 3, 3): rows dock, block, rel; columns x, y, yaw."""
        o = out.reshape(*out.shape[:-1], 3, 4)
        return np.concatenate([o[..., :2] * POS, np.arctan2(o[..., 3:4], o[..., 2:3])], -1)

    @torch.no_grad()
    def read(self, rgb: np.ndarray, proprio: np.ndarray) -> np.ndarray:
        dev = self.coords.device
        img = torch.from_numpy(np.ascontiguousarray(rgb)).to(dev).permute(2, 0, 1)[None].float() / 255.0
        pin = torch.from_numpy(np.asarray(proprio[:2], np.float32))[None].to(dev)
        return self.decode(self(img, pin).cpu().numpy()[0])


def inference_device() -> torch.device:
    """CUDA when present (latency budget: GPU hosts need mean < 10 ms/step), otherwise CPU."""
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
