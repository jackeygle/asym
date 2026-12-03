"""Paired PPO experiment. Run from the asym-dock project root."""
import csv
from pathlib import Path

import numpy as np
import torch

from ppo import full, train

OUT = Path(__file__).resolve().parent
original_rollout = train.rollout


class ApproachReward:
    def __init__(self, env):
        self.env = env

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.previous = info
        self.touched = False
        self.bonuses = []
        return obs, info

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        def distance(state):
            return np.linalg.norm(state["ee_pos"] - state["block_pos"])
        bonus = 0.0 if self.touched else np.clip(
            4 * (distance(self.previous) - distance(info)), -0.05, 0.05)
        self.bonuses.append(float(bonus))
        self.touched |= bool(info["in_contact"])
        self.previous = info
        return obs, reward, done, truncated, info


def shaped_rollout(env, net, seed, **kwargs):
    wrapper = ApproachReward(env)
    trajectory, info = original_rollout(wrapper, net, seed, **kwargs)
    trajectory = [(*row[:5], row[5] + bonus, row[6])
                  for row, bonus in zip(trajectory, wrapper.bonuses, strict=True)]
    return trajectory, info


@torch.inference_mode()
def compare():
    env = train.make_env(domain_rand=True, max_steps=200)
    try:
        with (OUT / "paired.csv").open("w") as f:
            w = csv.writer(f)
            w.writerow(["policy","seed","first_contact_step","closer_after_contact","zone","success"])
            for name, folder in [("baseline", Path("ppo")), ("approach", OUT)]:
                net = train.Policy().cuda().eval()
                net.load_state_dict(torch.load(folder / "full-policy.pt", weights_only=True))
                for seed in range(410000, 410100):
                    obs, _ = env.reset(seed=seed)
                    h = first = at_contact = None
                    for step in range(1,201):
                        dist, _, h = net(torch.as_tensor(obs["rgb"],device="cuda")[None],
                                         torch.as_tensor(obs["proprio"],device="cuda")[None], h)
                        action = (dist.probs.argmax(-1)[0].cpu().numpy()-5)/5
                        obs, _, done, truncated, info = env.step(action)
                        if first is None and info["in_contact"]:
                            first, at_contact = step, info["centroid_err"]
                        if done or truncated:
                            break
                    closer = first is not None and info["centroid_err"] < at_contact - 0.001
                    w.writerow([name,seed,first,int(closer),int(info["ever_in_zone"]),int(info["true_success"])])
                    f.flush()
    finally:
        env.close()


if __name__ == "__main__":
    full.OUT = OUT
    full.rollout = shaped_rollout
    full.main()
    compare()
