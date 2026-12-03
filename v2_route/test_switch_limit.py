"""Paired switch-threshold trial on B's original behind-dock test seeds."""
import csv
from pathlib import Path
from evaluate import Monitor, coords
from shifts import StressEnv
from submission.keypoints import LandmarkPolicy


def rollout(env, policy, seed, limit):
    obs, info = env.reset(seed=seed)
    policy.reset()
    control = Monitor(True)
    control.base.limit = limit
    policy.control = control
    crossed = mouth = False
    while True:
        action = policy.act(obs['rgb'], obs['proprio'])
        obs, _, done, truncated, info = env.step(action)
        _, _, front, side = coords(info)
        crossed |= front >= .045
        mouth |= .055 <= front <= .23 and abs(side) <= .055
        if done or truncated:
            return dict(crossed=int(crossed), mouth=int(mouth),
                        success=int(info['true_success']), switches=control.switches,
                        steps=info['step'])


def main():
    root = Path('runs/v2')
    with (root/'replays/results.csv').open() as stream:
        cases = list(csv.DictReader(stream))
    assert len({r['seed'] for r in cases}) == len(cases) == 64
    policy = LandmarkPolicy(root/'landmarks-24.pt',12)
    with (root/'switch5/paired.csv').open('w') as stream:
        writer = None
        for split in ('id', 'physics'):
            env = StressEnv(split)
            try:
                for case in cases:
                    if case['split'] != split:
                        continue
                    seed = int(case['seed'])
                    baseline = rollout(env,policy,seed,30)
                    trial = rollout(env,policy,seed,5)
                    row = dict(split=split,seed=seed,baseline_matches=int(
                        all(int(case[k])==v for k,v in baseline.items())))
                    for limit,result in [(30,baseline),(5,trial)]:
                        row.update({f'{k}_{limit}':v for k,v in result.items()})
                    if writer is None:
                        writer = csv.DictWriter(stream,row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
            finally:
                env.close()


if __name__ == '__main__':
    main()
