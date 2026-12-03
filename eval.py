from __future__ import annotations

import argparse
import multiprocessing as mp
from typing import Any

import numpy as np

from asym_dock.env import make_env
from submission.policy import load_policy


def _parse_seeds(spec: str) -> list[int]:
    if ":" in spec:
        parts = spec.split(":")
        start, end = int(parts[0]), int(parts[1])
        step = int(parts[2]) if len(parts) == 3 else 1
        return list(range(start, end, step))
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def _eval_chunk(args: tuple[str, list[int], str]) -> list[dict[str, Any]]:
    checkpoint, seeds, mode = args
    domain_rand = mode == "domain_rand"
    env = make_env(domain_rand=domain_rand)
    policy = load_policy(checkpoint)
    results: list[dict[str, Any]] = []

    for seed in seeds:
        obs, info = env.reset(seed=seed)
        policy.reset()
        total_reward = 0.0
        steps = 0
        done = False
        while not done:
            action = policy.act(obs["rgb"], obs["proprio"])
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            done = terminated or truncated

        results.append(
            {
                "seed": seed,
                "success": bool(info["true_success"]),
                "steps": steps,
                "return": float(total_reward),
                "final_centroid_err": float(info["centroid_err"]),
                "final_yaw_err": float(info["yaw_err"]),
            }
        )

    env.close()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a policy on asym-dock.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/starter_bc.pt")
    parser.add_argument("--seeds", type=str, default="100:120")
    parser.add_argument("--mode", type=str, choices=["nominal", "domain_rand"], default="nominal")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    seeds = _parse_seeds(args.seeds)
    workers = max(1, min(args.workers, len(seeds)))

    if workers == 1:
        rows = _eval_chunk((args.checkpoint, seeds, args.mode))
    else:
        chunks = [seeds[i::workers] for i in range(workers)]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=workers) as pool:
            nested = pool.map(_eval_chunk, [(args.checkpoint, c, args.mode) for c in chunks])
        rows = [r for sub in nested for r in sub]

    success_rate = 100.0 * float(np.mean([r["success"] for r in rows]))
    mean_steps = float(np.mean([r["steps"] for r in rows]))
    mean_ret = float(np.mean([r["return"] for r in rows]))
    mean_err = float(np.mean([r["final_centroid_err"] for r in rows]))

    print(
        f"mode={args.mode} | n={len(rows)} | success={success_rate:.1f}% "
        f"| mean_steps={mean_steps:.1f} | mean_return={mean_ret:.2f} | final_pos_err={mean_err:.3f}m"
    )


if __name__ == "__main__":
    main()
