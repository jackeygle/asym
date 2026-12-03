from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class Policy:
    """Base interface expected by the evaluator."""

    def reset(self) -> None:
        """Clear any episodic hidden state or frame buffer."""

    def act(self, rgb: np.ndarray, proprio: np.ndarray) -> np.ndarray:
        """Return a (2,) float32 velocity command in [-1, 1]."""
        raise NotImplementedError


class StarterBCNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(0.1),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(64, 32, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.1),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(32 * 8 * 8 + 4, 512),
            nn.LeakyReLU(0.1),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.1),
            nn.Linear(256, 2),
            nn.Tanh(),
        )

    def forward(self, img: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        feat = self.cnn(img)
        return self.head(torch.cat([feat, proprio], dim=-1))


class StarterBCPolicy(Policy):
    def __init__(self, model: StarterBCNet, device: torch.device) -> None:
        self.model = model.to(device).eval()
        self.device = device

    def reset(self) -> None:
        pass

    @torch.no_grad()
    def act(self, rgb: np.ndarray, proprio: np.ndarray) -> np.ndarray:
        img = torch.from_numpy(rgb).to(device=self.device, dtype=torch.float32)
        img = img.permute(2, 0, 1).unsqueeze(0) / 255.0
        prop = torch.from_numpy(np.asarray(proprio, dtype=np.float32)).to(self.device).unsqueeze(0)
        action = self.model(img, prop).squeeze(0).cpu().numpy()
        return np.clip(action, -1.0, 1.0).astype(np.float32)


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_policy(checkpoint_dir: str) -> Policy:
    ckpt_path = Path(checkpoint_dir)
    if ckpt_path.is_dir():
        ckpt_path = ckpt_path / "starter_bc.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = _select_device()
    model = StarterBCNet()
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    return StarterBCPolicy(model, device)
