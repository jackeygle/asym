"""Deterministic evaluation of a residual checkpoint against the zero-residual controller
on the same held-out layouts, with the same simulated pose noise (paired by seed).

id   : public randomized sampler, 1-2 distractors, public physics
wide : wider friction / CoM / mass, 0-4 distractors
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np


def _run(args):
    ckpt, split, seeds, exact, controller, noise = args
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)
    from routes.residual.env import ResidualEnv

    actor = None
    if ckpt != "zero":
        from routes.ppo.train_ppo import load_actor

        actor = load_actor(ckpt)
    env = ResidualEnv(wide_physics=(split == "wide"), max_distractors=4 if split == "wide" else 2, controller=controller,
                      noise=noise)
    if not exact:
        env.model.opt.noslip_iterations = 0
    rows = []
    for s in seeds:
        o, _ = env.reset(seed=s)
        zone = False
        while True:
            a = np.zeros(2) if actor is None else actor.act_det(o[None])[0]
            o, _, term, trunc, info = env.step(a)
            zone |= info["zone"]
            if term or trunc:
                break
        rows.append(dict(ckpt=Path(ckpt).name if ckpt != "zero" else "zero", split=split, seed=s,
                         success=int(info["success"]), ever_zone=int(zone), final_cm=round(100 * info["kp"], 2),
                         steps=env._step_count))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True, help="checkpoint paths and/or 'zero'")
    ap.add_argument("--seeds", default="70000:70200")
    ap.add_argument("--splits", default="id,wide")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", required=True)
    ap.add_argument("--controller", default="v1")
    ap.add_argument("--noise", type=float, default=1.0)
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split(":"))
    seeds = list(range(lo, hi))
    jobs = [(c, sp, seeds[i :: a.workers], True, a.controller, a.noise) for c in a.ckpt for sp in a.splits.split(",") for i in range(a.workers)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        rows = [r for ch in pool.map(_run, jobs) for r in ch]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["ckpt"], r["split"], r["seed"])))
    import pandas as pd

    d = pd.DataFrame(rows)
    print(d.groupby(["ckpt", "split"])[["success", "ever_zone"]].agg(["sum", "count"]).to_string())


if __name__ == "__main__":
    main()
