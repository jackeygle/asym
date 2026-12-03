from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from submission.policy import StarterBCNet, _select_device


def load_dataset(npz_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(npz_path)
    rgb = data["rgb"]
    proprio = data["proprio"]
    actions = data["actions"]
    episode_ids = data["episode_ids"]
    episode_success = data["episode_success"]

    keep_eps = np.flatnonzero(episode_success)
    mask = np.isin(episode_ids, keep_eps)
    return rgb[mask], proprio[mask], actions[mask]


def train(
    data_path: Path,
    out_path: Path,
    epochs: int = 120,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 0,
) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)

    rgb, proprio, actions = load_dataset(data_path)
    print(f"Loaded {len(actions)} transitions from {data_path}")

    ds = TensorDataset(
        torch.from_numpy(rgb),
        torch.from_numpy(proprio.astype(np.float32)),
        torch.from_numpy(actions.astype(np.float32)),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    device = _select_device()
    model = StarterBCNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.MSELoss()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    last_loss = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_count = 0
        for b_rgb, b_prop, b_act in loader:
            x = b_rgb.to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
            p = b_prop.to(device)
            y = b_act.to(device)

            pred = model(x, p)
            loss = loss_fn(pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            tr_loss += float(loss.item()) * len(y)
            tr_count += len(y)

        scheduler.step()
        last_loss = tr_loss / max(tr_count, 1)

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"epoch {epoch:02d}/{epochs} | train_mse={last_loss:.5f}")

    torch.save({"model_state_dict": model.state_dict(), "train_mse": last_loss}, out_path)
    print(f"Saved checkpoint to {out_path} (train_mse={last_loss:.5f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train single-frame BC baseline on asym-dock demos.")
    parser.add_argument("--data", type=Path, default=Path("data/demos.npz"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/starter_bc.pt"))
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train(args.data, args.out, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed)


if __name__ == "__main__":
    main()
