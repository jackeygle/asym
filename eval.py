# 本地评测入口。加载一个 checkpoint，让策略在指定 seed 生成的场景里逐步控制推杆。
from __future__ import annotations

import argparse
import multiprocessing as mp
from typing import Any

import numpy as np

from submission.policy import load_policy


def _parse_seeds(spec: str) -> list[int]:
    # 支持两种写法。100:120 表示 100 到 119，也可写 1,7,23 单独挑选回合。
    if ":" in spec:
        parts = spec.split(":")
        start, end = int(parts[0]), int(parts[1])
        # 第三段是步长，例如 200:210:2 会评测 200、202、204、206、208 五局。
        step = int(parts[2]) if len(parts) == 3 else 1
        return list(range(start, end, step))
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def _eval_chunk(args: tuple[str, list[int], str] | tuple[str, list[int], str, str]) -> list[dict[str, Any]]:
    # 每个评测进程各自创建环境并加载一次模型，随后复用它们跑分给该进程的所有 seed。
    checkpoint, seeds, mode = args[:3]
    if len(args) == 4 and args[3] == "fixed":
        from fixed_env import make_env
    else:
        from asym_dock.env import make_env
    # mode 选择采样规则，seed 决定这套规则下抽到哪个场景。即使用同一编号，换模式也可能改变布局和物理参数。
    domain_rand = mode == "domain_rand"
    env = make_env(domain_rand=domain_rand)
    policy = load_policy(checkpoint)
    results: list[dict[str, Any]] = []

    for seed in seeds:
        # reset(seed) 生成本局布局并返回首帧。策略也要 reset，避免带入上一局的历史状态。
        obs, info = env.reset(seed=seed)
        # 环境 reset 负责摆物体，策略 reset 负责清除历史帧或内部记忆。两者各自只在回合开始时调用一次。
        policy.reset()
        total_reward = 0.0
        steps = 0
        done = False
        while not done:
            # 闭环控制：策略只读图像和推杆状态，动作改变环境，下一步就会看到动作造成的结果。
            action = policy.act(obs["rgb"], obs["proprio"])
            # 这一行右侧执行第 t 步动作，左侧 obs 接到第 t+1 步的新观测。info 可以含积木真值，上一行 act 的参数里只有 rgb 和 proprio。
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            done = terminated or truncated

        # 每局只记一行。是否通过以末步 true_success 为准，累计奖励和最终误差另行记录。
        results.append(
            {
                "seed": seed,
                "success": bool(info["true_success"]),
                # steps 是本局调用 act 的次数。return 是从开局到结束所有步奖励的和，末步的位置、朝向误差分别以米、弧度记录。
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
    # 使用与示范种子 0–119 不重叠的验证集。
    parser.add_argument("--seeds", type=str, default="1000:1020")
    # 公开脚本提供标称和随机化两种模式；README 中的私有 400 回合由出题方另外运行。
    parser.add_argument("--mode", type=str, choices=["nominal", "domain_rand"], default="nominal")
    parser.add_argument("--env", choices=["starter", "fixed"], default="starter")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    seeds = _parse_seeds(args.seeds)
    workers = max(1, min(args.workers, len(seeds)))

    if workers == 1:
        rows = _eval_chunk((args.checkpoint, seeds, args.mode, args.env))
    else:
        # 将 seed 轮流分给各进程，避免同一个 seed 在多个进程重复评测（输入本身不重复时）。
        # 例如 4 个 seed 配 2 个进程，seeds[0::2] 取第 0、2 项，另一个进程取第 1、3 项。各进程独立完成整局。
        chunks = [seeds[i::workers] for i in range(workers)]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=workers) as pool:
            nested = pool.map(_eval_chunk, [(args.checkpoint, c, args.mode, args.env) for c in chunks])
        rows = [r for sub in nested for r in sub]

    # 每个回合等权重。布尔成功标记的均值乘 100 得到百分比，最终位置误差以米报告。
    success_rate = 100.0 * float(np.mean([r["success"] for r in rows]))
    # 例如 20 局中 3 局的 true_success 为真，success_rate 就是 15%。提前成功的短回合和超时的长回合各算一票。
    mean_steps = float(np.mean([r["steps"] for r in rows]))
    mean_ret = float(np.mean([r["return"] for r in rows]))
    mean_err = float(np.mean([r["final_centroid_err"] for r in rows]))

    print(
        f"env={args.env} | mode={args.mode} | n={len(rows)} | success={success_rate:.1f}% "
        f"| mean_steps={mean_steps:.1f} | mean_return={mean_ret:.2f} | final_pos_err={mean_err:.3f}m"
    )


if __name__ == "__main__":
    main()
