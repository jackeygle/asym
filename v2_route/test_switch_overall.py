"""Measure the 5-step B policy on the original four-condition confirmation suite."""
import csv
from pathlib import Path
from shifts import StressEnv
from evaluate import coords
from submission.keypoints import LandmarkPolicy
from test_switch_limit import rollout


class LayoutEnv(StressEnv):
    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.behind = coords(info)[2] < 0
        return obs, info


def main():
    root = Path('runs/v2')
    policy = LandmarkPolicy(root/'landmarks-24.pt',12)
    with (root/'switch5/overall.csv').open('w') as stream:
        writer = None
        for split in ('id','physics','visual','combined'):
            env = LayoutEnv(split)
            try:
                for seed in range(32000,32064):
                    outcome = rollout(env,policy,seed,5)
                    row = dict(split=split,seed=seed,behind=int(env.behind),**outcome)
                    if writer is None:
                        writer = csv.DictWriter(stream,row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
            finally:
                env.close()


if __name__ == '__main__':
    main()
