"""Snapshot available evaluations and diagnose reproducible V2 failures.

Run from v2_route with PYTHONPATH=.:.. and MUJOCO_GL=egl.
The audit never overwrites the original evaluation results or controller defaults.
"""
import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'runs/v2/failure_audit'


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w') as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def inventory():
    snapshot = OUT / 'source_snapshot'
    snapshot.mkdir(parents=True, exist_ok=True)
    rows = []
    for pattern in ('paired-*.csv', 'check-*.csv'):
        for path in sorted((ROOT / 'runs/v2').glob(pattern)):
            # Reuse the first snapshot: ongoing evaluations must not change denominators.
            dest = snapshot / path.name
            if not dest.exists():
                shutil.copy2(path, dest)
            for row in csv.DictReader(dest.open()):
                rows.append(dict(source=path.name, **row))
    write_csv(OUT / 'all_outcomes.csv', rows)
    failures = [r for r in rows if r['success'] == '0']
    for row in failures:
        gif = ROOT / 'runs/v2/replays' / (row['seed'] + '.gif')
        # Existing GIFs are id/RGB/A, not evidence for physics, B, or oracle runs.
        row['gif'] = str(gif.relative_to(OUT.parent)) if (
            gif.exists() and row['split'] == 'id' and row['variant'] == 'A'
            and row['source'].startswith('paired')) else ''
    write_csv(OUT / 'failures.csv', failures)
    groups = defaultdict(list)
    for row in rows:
        groups[(row['source'].split('-')[0], row['group'], row['split'], row['variant'])].append(row)
    counts = []
    for key, group in sorted(groups.items()):
        counts.append(dict(evaluation=key[0], group=key[1], split=key[2], variant=key[3],
                           total=len(group), success=sum(int(r['success']) for r in group),
                           failed=sum(r['success'] == '0' for r in group)))
    write_csv(OUT / 'counts.csv', counts)
    (OUT / 'inventory.json').write_text(json.dumps(dict(
        rows=len(rows), failures=len(failures), paired_expected=512,
        paired_available=sum(r['source'].startswith('paired') for r in rows),
        groups=counts), indent=2) + '\n')
    return rows


def contacts(env):
    block, dock = set(env._block_geom_ids), set(env._dock_wall_geom_ids)
    pin = {i for i in range(env.model.ngeom) if 'pin' in (env.model.geom(i).name or '')}
    wall = touch = pinwall = False
    for c in env.data.contact:
        a, b = int(c.geom1), int(c.geom2)
        wall |= (a in block and b in dock) or (b in block and a in dock)
        touch |= (a in block and b in pin) or (b in block and a in pin)
        pinwall |= (a in pin and b in dock) or (b in pin and a in dock)
    return int(wall), int(touch), int(pinwall)


def diagnose(cases, modes, output):
    from shifts import StressEnv
    from evaluate import Monitor, coords
    from submission.keypoints import LandmarkPolicy
    from submission.staging import StagingController

    policy = LandmarkPolicy(str(ROOT / 'runs/v2/landmarks-24.pt'), 12)
    results = []
    traces = OUT / 'traces'
    traces.mkdir(exist_ok=True)
    for split, seed in cases:
        for mode in modes:
            env = StressEnv(split)
            oracle = mode.startswith('oracle')
            if oracle:
                env.render = lambda: None
            obs, info = env.reset(seed=seed)
            control = Monitor(mode.endswith('_B'))
            if mode.endswith('_staged'):
                control.base.staged = True
                control.base.restart()
            policy.reset()
            policy.control = control
            records = []
            # Capture the exact estimated info supplied to the controller.
            estimated = {}
            class Capture:
                def act(self, state):
                    estimated.clear()
                    estimated.update(state)
                    return control.act(state)
            policy.control = Capture()
            while True:
                _, _, f, s = coords(info)
                wall, touch, pinwall = contacts(env)
                if info['true_success'] or info['step'] >= env.max_steps:
                    action = np.zeros(2)
                else:
                    state = info
                    if mode == 'oracle_matched':
                        # Match LandmarkPolicy's conservative stopping gate, so this
                        # contrast changes pose estimation rather than stop thresholds.
                        state = dict(info, in_dock_zone=info['centroid_err'] < .020 and info['yaw_err'] < .17)
                    action = control.act(state) if oracle else policy.act(obs['rgb'], obs['proprio'])
                rec = dict(step=info['step'], front=f, side=s, distance=info['centroid_err'],
                           yaw=info['yaw_err'], success=int(info['true_success']), zone=int(info['in_dock_zone']),
                           wall=wall, pin_block=touch, pin_wall=pinwall, staged=int(control.base.staged),
                           switches=control.switches, pushing=int(control.base.control.pushing),
                           pin_x=info['ee_pos'][0], pin_y=info['ee_pos'][1],
                           block_x=info['block_pos'][0], block_y=info['block_pos'][1],
                           action_x=action[0], action_y=action[1])
                if not oracle:
                    rec.update(pos_error=np.linalg.norm(estimated['block_pos']-info['block_pos']),
                               dock_error=np.linalg.norm(estimated['target_pos']-info['target_pos']),
                               yaw_est_error=abs(np.arctan2(np.sin(estimated['block_yaw']-info['block_yaw']),
                                                          np.cos(estimated['block_yaw']-info['block_yaw']))),
                               estimated_zone=int(estimated['in_dock_zone']))
                records.append(rec)
                if info['true_success'] or info['step'] >= env.max_steps:
                    break
                obs, _, terminated, truncated, info = env.step(action)
                if (terminated or truncated) and not info['true_success'] and info['step'] < env.max_steps:
                    raise RuntimeError('Unexpected early termination')
            write_csv(traces / f'{split}-{seed}-{mode}.csv', records)
            last = records[-1]
            tail = records[-30:]
            result = dict(split=split, seed=seed, mode=mode, success=last['success'], steps=last['step'],
                          distance=last['distance'], yaw_deg=np.degrees(last['yaw']),
                          switches=last['switches'], wall_steps=sum(r['wall'] for r in records),
                          pin_block_steps=sum(r['pin_block'] for r in records),
                          pin_wall_steps=sum(r['pin_wall'] for r in records),
                          tail_block_motion=np.linalg.norm(np.array([last['block_x'], last['block_y']])-
                              np.array([tail[0]['block_x'], tail[0]['block_y']])),
                          tail_pin_wall_steps=sum(r['pin_wall'] for r in tail),
                          tail_pin_block_steps=sum(r['pin_block'] for r in tail),
                          tail_wall_steps=sum(r['wall'] for r in tail),
                          tail_boundary_steps=sum(max(abs(r['pin_x']), abs(r['pin_y'])) > .29 for r in tail),
                          mean_pos_error=np.mean([r.get('pos_error', 0) for r in records]),
                          max_dock_error=max(r.get('dock_error', 0) for r in records),
                          false_stop_steps=sum(r.get('estimated_zone', 0) and not r['zone'] for r in records))
            results.append(result)
            print(json.dumps(result, default=lambda value: value.item()), flush=True)
            env.close()
            write_csv(OUT / output, results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--diagnose', action='store_true')
    parser.add_argument('--cohort', action='store_true')
    parser.add_argument('--output', default='diagnostics.csv')
    parser.add_argument('--modes', nargs='+', default=['rgb_A', 'rgb_B', 'oracle_A', 'rgb_staged', 'oracle_staged'])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = inventory()
    if args.diagnose:
        if args.cohort:
            cases = sorted({(r['split'], int(r['seed'])) for r in rows
                            if r['source'].startswith('paired') and r['group'] in ('behind', 'front')})
        else:
            cases = [('id', seed) for seed in [920417, 921202, 922800]]
        diagnose(cases, args.modes, args.output)


if __name__ == '__main__':
    main()
