from __future__ import annotations

import multiprocessing as mp
import os
import time

import numpy as np

from asym_dock.env import AsymDockEnv


def _worker_rollout(args: tuple[int, int]) -> int:
    worker_id, steps = args
    env = AsymDockEnv(domain_rand=True)
    obs, _ = env.reset(seed=worker_id * 1000)
    assert obs["rgb"].shape == (128, 128, 3) and obs["rgb"].dtype == np.uint8
    rng = np.random.default_rng(worker_id)
    for _ in range(steps):
        action = rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            env.reset()
    env.close()
    return steps


def main() -> None:
    print(f"MUJOCO_GL={os.environ.get('MUJOCO_GL', '<default>')}")

    env = AsymDockEnv(domain_rand=True)
    obs, info = env.reset(seed=42)
    rgb = obs["rgb"]
    proprio = obs["proprio"]
    assert rgb.shape == (128, 128, 3), f"unexpected rgb shape: {rgb.shape}"
    assert rgb.dtype == np.uint8, f"unexpected rgb dtype: {rgb.dtype}"
    assert proprio.shape == (4,) and proprio.dtype == np.float32
    print(f"Render check OK: rgb={rgb.shape} {rgb.dtype}, proprio={proprio.shape} {proprio.dtype}")

    single_steps = 200
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    for _ in range(single_steps):
        _, _, terminated, truncated, _ = env.step(rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32))
        if terminated or truncated:
            env.reset()
    t1 = time.perf_counter()
    env.close()
    single_fps = single_steps / (t1 - t0)
    print(f"Single-process FPS: {single_fps:.1f} ({single_steps} steps in {t1 - t0:.2f}s)")

    n_workers = min(4, os.cpu_count() or 2)
    per_worker = 150
    ctx = mp.get_context("spawn")
    t2 = time.perf_counter()
    with ctx.Pool(processes=n_workers) as pool:
        total = sum(pool.map(_worker_rollout, [(i, per_worker) for i in range(n_workers)]))
    t3 = time.perf_counter()
    multi_fps = total / (t3 - t2)
    print(f"Spawn {n_workers}-worker FPS: {multi_fps:.1f} ({total} steps in {t3 - t2:.2f}s)")


if __name__ == "__main__":
    main()
