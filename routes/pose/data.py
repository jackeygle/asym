"""Generate labelled RGB frames for the pose estimator.

Behaviour: the geometric controller (presets v1/v2) driven by true poses (states like the
ones the deployed policy visits), random smooth actions, and near-dock placements.
Appearance: 80% per-episode visual randomization (StudentEnv), 20% public appearance.
Physics: wide ranges with 0-4 distractors.
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

_ENVS = None


def _labels(env) -> np.ndarray:
    from asym_dock.scene import quat_to_yaw, wrap_angle

    adr = env._target_qpos_adr
    b = env.data.qpos[adr : adr + 2].copy()
    byaw = quat_to_yaw(env.data.qpos[adr + 3 : adr + 7])
    g, gyaw = env.target_pos.copy(), float(env.target_yaw)
    c, s = math.cos(gyaw), math.sin(gyaw)
    rel = np.array([[c, s], [-s, c]]) @ (b - g)
    ryaw = wrap_angle(byaw - gyaw)
    # dock (x, y, yaw), block (x, y, yaw), block relative to dock (x, y, yaw)
    return np.array([g[0], g[1], gyaw, b[0], b[1], byaw, rel[0], rel[1], ryaw], dtype=np.float32)


def _episode(env, rng, every: int, v2_prob: float = 0.0):
    from submission.dock_controller import make_controller

    mode = rng.choice(["controller", "random", "near"], p=[0.6, 0.2, 0.2])
    rgb, prop, _ = env.reset(seed=int(rng.integers(10_000_000, 2_000_000_000)))
    if mode == "near" and env._near_start(rng):
        obs = env._get_obs()
        rgb, prop = obs["rgb"], obs["proprio"]
    # behaviour controller: v2 (dock-aware + stuck recovery) with probability v2_prob, else v1
    ctrl = make_controller("v2" if rng.random() < v2_prob else "v1")
    a = rng.uniform(-1, 1, 2)
    frames, props, labels = [], [], []
    eps = rng.choice([0.0, 0.2, 0.5])
    for t in range(200):
        if t % every == 0:
            frames.append(rgb)
            props.append(prop)
            labels.append(_labels(env))
        lab = _labels(env)
        if mode == "random":
            a = np.clip(0.8 * a + 0.2 * rng.uniform(-1, 1, 2) * 2, -1, 1)
            act = a
        else:
            zone = math.hypot(lab[6], lab[7]) <= 0.025 and abs(lab[8]) <= math.radians(12)
            act = ctrl.act(lab[3:5].astype(np.float64), np.asarray(prop[:2], np.float64), lab[0:2].astype(np.float64),
                           float(lab[5]), float(lab[2]), zone)
            if rng.random() < eps:
                act = rng.uniform(-1, 1, 2)
        rgb, prop, _, done, _ = env.step_world(act)
        if done:
            break
    return frames, props, labels


def _work(args):
    global _ENVS
    seed, n_episodes, every, v2_prob = args
    os.environ.setdefault("MUJOCO_GL", "egl")
    from routes.ppo.student_env import StudentEnv

    if _ENVS is None:
        _ENVS = (StudentEnv(visual_rand=True), StudentEnv(visual_rand=False))
    rng = np.random.default_rng(seed)
    F, P, L, V, E = [], [], [], [], []
    for k in range(n_episodes):
        vis = rng.random() < 0.8
        f, p, lab = _episode(_ENVS[0] if vis else _ENVS[1], rng, every, v2_prob)
        F += f
        P += p
        L += lab
        V += [vis] * len(f)
        E += [seed * 10_000 + k] * len(f)
    return (np.asarray(F, np.uint8), np.asarray(P, np.float32), np.asarray(L, np.float32),
            np.asarray(V, bool), np.asarray(E, np.int64))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--v2-prob", type=float, default=0.0, help="share of controller episodes driven by controller v2")
    a = ap.parse_args()
    per = [a.episodes // a.workers + (i < a.episodes % a.workers) for i in range(a.workers)]
    jobs = [(a.seed * 1000 + i, n, a.every, a.v2_prob) for i, n in enumerate(per) if n]
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        res = pool.map(_work, jobs)
    out = {k: np.concatenate([r[i] for r in res]) for i, k in enumerate(["rgb", "proprio", "labels", "visual", "episode"])}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **out)
    print(f"wrote {a.out}: {len(out['rgb'])} frames, {a.episodes} episodes, "
          f"{out['visual'].mean():.0%} randomized appearance", flush=True)


if __name__ == "__main__":
    main()
