"""Closed-loop evaluation of a policy on a local proxy of the four held-out conditions.

  MUJOCO_GL=egl python -m routes.shift_eval --checkpoint submission/checkpoint --seeds 52000:52200 --out shift.csv

Conditions: base (starter domain randomization), physics (wider friction, centre-of-mass and mass ranges),
visual (camera pose and field of view, light direction and colour, distractor colours, procedural table
texture), combined (both). The shift parameters come from a separate RNG per seed, so the initial layout
of a seed is identical in all four conditions and the conditions can be compared pairwise. These ranges
are our own guess at the hidden splits, not the graders' values. The report numbers use seeds 52000:52200,
which no model selection ever touched.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import multiprocessing as mp
import os

import numpy as np

MODES = ("base", "physics", "visual", "combined")


def _shift_env(mode, seed):
    from asym_dock.env import AsymDockEnv
    from asym_dock.scene import BLOCK_NOMINAL_MASS, CAM_NOMINAL_POS, CAM_NOMINAL_TARGET, look_at_quat

    class ShiftEnv(AsymDockEnv):
        def __init__(self):
            self.physics = mode in ("physics", "combined")
            self.visual = mode in ("visual", "combined")
            self.physics_rng = np.random.default_rng([seed, 610])
            self.visual_rng = np.random.default_rng([seed, 611])
            super().__init__(domain_rand=True, enable_table_texture=self.visual, max_distractors=2)

        def _sample_episode_params(self, rng):
            params = super()._sample_episode_params(rng)
            if self.physics:
                s = self.physics_rng
                params.update(mu=s.uniform(0.12, 0.85), com_offset=s.uniform(-0.05, 0.05),
                              block_mass=BLOCK_NOMINAL_MASS * s.uniform(0.55, 1.65))
            return params

        def _apply_visuals(self, params, rng):
            super()._apply_visuals(params, rng)
            if not self.visual:
                return
            model, s = self.model, self.visual_rng
            camera = model.camera("overhead")
            camera.pos[:] = CAM_NOMINAL_POS + s.uniform([-0.045, -0.035, -0.035], [0.045, 0.035, 0.035])
            camera.quat[:] = look_at_quat(camera.pos, CAM_NOMINAL_TARGET + np.r_[s.uniform(-0.025, 0.025, 2), 0.0])
            camera.fovy[:] = s.uniform(44.0, 56.0)
            direction = np.r_[s.uniform(-0.65, 0.65, 2), -1.0]
            model.light_dir[0] = direction / np.linalg.norm(direction)
            model.light_diffuse[0] = s.uniform(0.45, 0.90, 3)
            for geoms in self._dist_geom_ids:
                model.geom_rgba[list(geoms), :3] = s.uniform(0.15, 0.76, 3)
            tex = model.texture("table_tex").id
            h, w = int(model.tex_height[tex]), int(model.tex_width[tex])
            y, x = np.indices((h, w))
            kx, ky = s.integers(2, 8, 2)
            waves = np.sin(2 * np.pi * (kx * x / w + ky * y / h) + s.uniform(0, 2 * np.pi))
            colors = s.uniform(145, 210, 3) + 22 * waves[..., None]
            start = int(model.tex_adr[tex])
            model.tex_data[start : start + h * w * 3] = colors.astype(np.uint8).ravel()

    return ShiftEnv()


def evaluate(policy, env, seed):
    obs, info = env.reset(seed=seed)
    pose = np.round(np.r_[env.data.qpos, env.data.mocap_pos.ravel(), env.data.mocap_quat.ravel()], 10)
    layout = hashlib.sha256(pose.tobytes()).hexdigest()[:16]  # must match across the four conditions
    policy.reset()
    contact, reached = False, False
    while True:
        obs, _, terminated, truncated, info = env.step(policy.act(obs["rgb"], obs["proprio"]))
        contact |= bool(info["in_contact"])
        reached |= bool(info["ever_in_zone"])
        if terminated or truncated:
            return dict(seed=seed, layout=layout, contact=int(contact), zone=int(reached),
                        success=int(info["true_success"]), steps=info["step"],
                        final_cm=100 * info["centroid_err"], yaw_deg=float(np.rad2deg(info["yaw_err"])))


def _run(job):
    loader, ckpt, mode, seeds = job
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)
    module, fn = loader.split(":")
    policy = getattr(importlib.import_module(module), fn)(ckpt)
    rows = []
    for seed in seeds:
        env = _shift_env(mode, seed)
        try:
            rows.append(dict(condition=mode, **evaluate(policy, env, seed)))
        finally:
            env.close()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--loader", default="submission.policy:load_policy")
    ap.add_argument("--checkpoint", default="submission/checkpoint")
    ap.add_argument("--seeds", default="52000:52200")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split(":"))
    seeds, modes = list(range(lo, hi)), a.modes.split(",")
    k = max(1, a.workers // len(modes))
    jobs = [(a.loader, a.checkpoint, m, seeds[i::k]) for m in modes for i in range(k)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        rows = sorted((r for chunk in pool.map(_run, jobs) for r in chunk), key=lambda r: (r["condition"], r["seed"]))
    import csv

    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for m in modes:
        s = [r["success"] for r in rows if r["condition"] == m]
        print(f"{m:9s} {sum(s)}/{len(s)}")
    print("TOTAL", sum(r["success"] for r in rows), "/", len(rows))


if __name__ == "__main__":
    main()
