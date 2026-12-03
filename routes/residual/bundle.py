"""Build the submission checkpoint from the trained pose CNN and residual actor.

  python -m routes.residual.bundle --pose runs/pose/res/policy.pt \
      --actor runs/residual/actor_006M.pt --out submission/checkpoint/policy.pt

The deployed controller is preset v7 (submission/dock_controller.py), fixed in
submission/pose_residual.py; the checkpoint holds only the two networks.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch


def save_bundle(pose_ckpt: str, actor_ckpt: str, out: str) -> None:
    pst = torch.load(pose_ckpt, map_location="cpu", weights_only=True)
    ast = torch.load(actor_ckpt, map_location="cpu", weights_only=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "pose_residual_v1", "pose_state": pst["state_dict"], "arch": pst.get("arch", "small"),
                "dock_frames": int(pst.get("dock_frames", 5)), "actor": ast["actor"], "obs_dim": ast["obs_dim"],
                "state_std": bool(ast.get("state_std", False)), "controller": "v7"}, out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", required=True, help="pose CNN checkpoint written by routes/pose/train.py")
    ap.add_argument("--actor", required=True, help="residual actor checkpoint written by routes/ppo/train_ppo.py")
    ap.add_argument("--out", default="submission/checkpoint/policy.pt")
    a = ap.parse_args()
    save_bundle(a.pose, a.actor, a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
