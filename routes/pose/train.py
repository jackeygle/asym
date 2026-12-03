"""Train the pose CNN on frames from routes.pose.data and report held-out pose errors."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from submission.pose_net import POS, PoseCNN


def targets(labels: np.ndarray) -> np.ndarray:
    out = []
    for k in range(3):  # dock, block, rel (label order from routes.pose.data)
        x, y, yaw = labels[:, 3 * k], labels[:, 3 * k + 1], labels[:, 3 * k + 2]
        out.append(np.stack([x / POS, y / POS, np.cos(yaw), np.sin(yaw)], 1))
    return np.concatenate(out, 1).astype(np.float32)


def augment(x: torch.Tensor) -> torch.Tensor:
    B = x.shape[0]
    pad = 4
    xp = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    ox, oy = np.random.randint(0, 2 * pad + 1, 2)  # one shift per batch keeps this cheap
    x = xp[:, :, oy : oy + 128, ox : ox + 128]
    gain = torch.empty(B, 3, 1, 1, device=x.device).uniform_(0.85, 1.15)
    bias = torch.empty(B, 1, 1, 1, device=x.device).uniform_(-0.08, 0.08)
    return (x * gain + bias + 0.01 * torch.randn_like(x)).clamp(0, 1)


def errors(pred: np.ndarray, labels: np.ndarray) -> dict:
    p = PoseCNN.decode(pred)
    res = {}
    for k, name in enumerate(["dock", "block", "rel"]):
        dp = np.linalg.norm(p[:, k, :2] - labels[:, 3 * k : 3 * k + 2], axis=1)
        dy = np.abs((p[:, k, 2] - labels[:, 3 * k + 2] + math.pi) % (2 * math.pi) - math.pi)
        res[f"{name}_pos_cm_median"] = round(100 * float(np.median(dp)), 2)
        res[f"{name}_pos_cm_p90"] = round(100 * float(np.quantile(dp, 0.9)), 2)
        res[f"{name}_yaw_deg_median"] = round(float(np.degrees(np.median(dy))), 2)
        if name == "rel":  # relative-head accuracy at docking precision
            res["rel_within_1cm_3deg"] = round(float(np.mean((dp < 0.01) & (dy < math.radians(3)))), 3)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--arch", default="small", choices=["small", "res"])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)
    d = np.load(a.data)
    rgb, prop, lab, vis, ep = d["rgb"], d["proprio"], d["labels"], d["visual"], d["episode"]
    tgt = targets(lab)
    eps = np.unique(ep)
    val_eps = set(np.random.default_rng(0).choice(eps, max(1, len(eps) // 20), replace=False).tolist())
    is_val = np.array([e in val_eps for e in ep])
    tr, va = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    print(f"train {len(tr)} frames, val {len(va)} frames ({len(val_eps)} episodes)", flush=True)

    dev = "cuda"
    net = PoseCNN(a.arch).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * len(tr) // a.bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05)
    rgb_t = torch.from_numpy(rgb)  # uint8 in host memory
    w = torch.tensor([1, 1, 0.5, 0.5] * 3, device=dev) * torch.tensor([1.0] * 4 + [2.0] * 4 + [0.5] * 4, device=dev)

    def predict(idx):
        net.eval()
        outs = []
        with torch.no_grad():
            for s in range(0, len(idx), 512):
                j = idx[s : s + 512]
                x = rgb_t[j].to(dev).permute(0, 3, 1, 2).float() / 255
                outs.append(net(x, torch.from_numpy(prop[j, :2]).to(dev)).cpu().numpy())
        net.train()
        return np.concatenate(outs)

    step = 0
    for epoch in range(a.epochs):
        perm = np.random.permutation(tr)
        tot = 0.0
        for s in range(0, len(perm) - a.bs + 1, a.bs):
            j = np.sort(perm[s : s + a.bs])
            x = rgb_t[j].to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
            x = augment(x)
            y = torch.from_numpy(tgt[j]).to(dev)
            out = net(x, torch.from_numpy(prop[j, :2]).to(dev))
            loss = ((out - y) ** 2 * w).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
            step += 1
        pv = predict(va)
        e_all = errors(pv, lab[va])
        print(f"epoch {epoch + 1}/{a.epochs} loss {tot / max(1, len(perm) // a.bs):.4f} val {e_all}", flush=True)

    pv = predict(va)
    report = {"all": errors(pv, lab[va]), "randomized_appearance": errors(pv[vis[va]], lab[va][vis[va]]),
              "public_appearance": errors(pv[~vis[va]], lab[va][~vis[va]]),
              "train_frames": int(len(tr)), "val_frames": int(len(va))}
    (a.out / "pose_errors.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)
    torch.save({"format": "pose_cnn_v1", "state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
                "dock_frames": 5, "arch": a.arch, "mode": "world"},
               a.out / "policy.pt")


if __name__ == "__main__":
    main()
