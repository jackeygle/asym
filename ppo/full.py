"""Fixed-budget, from-scratch PPO and independent end-to-end evaluation."""
import csv

import numpy as np
import torch

from ppo.train import OUT, Policy, make_env, rollout, update


def main():
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    policy = Policy().cuda()
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.0003)
    checkpoint = OUT / "full-training.pt"
    start = 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        policy.load_state_dict(saved["policy"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        rng.bit_generator.state = saved["numpy_rng"]
        start = saved["updates"]
    env = make_env(domain_rand=True, max_steps=200)
    try:
        for k in range(start, 256):
            episodes = [rollout(env, policy, 305000 + 4*k + j)[0] for j in range(4)]
            update(policy, optimizer, episodes, rng)
            if (k + 1) % 4 == 0:
                tmp = checkpoint.with_suffix(".tmp")
                torch.save(dict(policy=policy.state_dict(), optimizer=optimizer.state_dict(),
                                updates=k+1, cuda_rng=torch.cuda.get_rng_state(),
                                numpy_rng=rng.bit_generator.state), tmp)
                tmp.replace(checkpoint)
                print(f"updates={k+1} episodes={(k+1)*4}", flush=True)
        torch.save(policy.state_dict(), OUT / "full-policy.pt")
        policy.eval()
        results = OUT / "full-eval.csv"
        completed = set()
        if results.exists():
            with results.open() as f:
                completed = {int(row["seed"]) for row in csv.DictReader(f)}
        with results.open("a") as f:
            writer = csv.writer(f)
            if not completed:
                writer.writerow(["seed", "steps", "ever_in_zone", "success"])
            for seed in range(410000, 410100):
                if seed in completed:
                    continue
                traj, info = rollout(env, policy, seed, deterministic=True)
                writer.writerow([seed, len(traj), int(info["ever_in_zone"]), int(info["true_success"])])
                f.flush()
    finally:
        env.close()


if __name__ == "__main__":
    main()
