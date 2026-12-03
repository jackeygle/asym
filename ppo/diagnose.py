"""Replay the fixed evaluation seeds and measure contact and position progress."""
from collections import Counter
import csv
import json

import numpy as np
import torch

from ppo.train import OUT, Policy, make_env


@torch.inference_mode()
def main():
    net = Policy().cuda().eval()
    net.load_state_dict(torch.load(OUT / 'full-policy.pt', weights_only=True))
    env = make_env(domain_rand=True, max_steps=200)
    counts = Counter()
    try:
        with (OUT / 'diagnostics.csv').open('w') as f:
            writer = csv.writer(f)
            writer.writerow(['seed','steps','contact_steps','initial_m','closest_m','final_m','max_displacement_m','ever_in_zone','success'])
            for seed in range(410000, 410100):
                obs, info = env.reset(seed=seed)
                start = info['block_pos'].copy()
                closest = initial = info['centroid_err']
                contacts = 0
                displacement = 0.
                h = None
                for step in range(1,201):
                    dist, _, h = net(torch.as_tensor(obs['rgb'], device='cuda')[None],
                                     torch.as_tensor(obs['proprio'], device='cuda')[None], h)
                    ids = dist.probs.argmax(-1)[0].cpu().numpy()
                    counts[tuple(map(int,ids-5))] += 1
                    obs, _, done, truncated, info = env.step((ids-5)/5)
                    contacts += int(info['in_contact'])
                    closest = min(closest, info['centroid_err'])
                    displacement = max(displacement, np.linalg.norm(info['block_pos']-start))
                    if done or truncated:
                        break
                writer.writerow([seed,step,contacts,initial,closest,info['centroid_err'],displacement,int(info['ever_in_zone']),int(info['true_success'])])
                f.flush()
        print(json.dumps([(a,n) for a,n in counts.most_common()]))
    finally:
        env.close()


if __name__ == '__main__':
    main()
