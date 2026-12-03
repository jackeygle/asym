"""Paired regression of the geometric controller against V2's B policy.

Run from v2_route:
MUJOCO_GL=egl PYTHONPATH=.:.. ../.venv/bin/python test_planned.py --input oracle --count 8
All controllers get the same observations, stopping thresholds and 200-step budget.
"""
import argparse
import csv
import json
import hashlib
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from evaluate import Monitor, choose, coords
from shifts import StressEnv
from submission.planned import PlannedController


def scenarios(count, split, group):
    # Keep development and held-out layouts explicit; no success-based filtering.
    first = 920000 if group == 'behind' else 930000
    band = first + (3200 if split == 'physics' else 0)
    env = StressEnv(split)
    env.render = lambda: None
    try:
        return [choose(env, band+100*n, group=='behind') for n in range(count)]
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', choices=['oracle','rgb'], default='oracle')
    parser.add_argument('--count', type=int, default=8)
    parser.add_argument('--splits', nargs='+', default=['id'])
    parser.add_argument('--groups', nargs='+', default=['behind','front'])
    parser.add_argument('--modes', nargs='+', default=['B','planned'])
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--out', default='runs/v2/planned_dev')
    parser.add_argument('--gifs', action='store_true')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out/'traces').mkdir(exist_ok=True)
    (out/'config.json').write_text(json.dumps(vars(args), indent=2)+'\n')
    sources = [Path('submission') / name for name in ['planned.py','geometry.py','controller.py','staging.py','recovery.py','keypoints.py']]
    sources += [Path('evaluate.py'),Path('test_planned.py'),Path('runs/v2/landmarks-24.pt')]
    (out/'source_hashes.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                                                   for p in sources},indent=2)+'\n')
    policy = None
    if args.input == 'rgb':
        from submission.keypoints import LandmarkPolicy
        policy = LandmarkPolicy('runs/v2/landmarks-24.pt',12)
    rows = []
    for split in args.splits:
        env = StressEnv(split)
        if args.input == 'oracle' and not args.gifs:
            env.render = lambda: None
        for group in args.groups:
            seeds = args.seeds if args.seeds else scenarios(args.count,split,group)
            for seed in seeds:
                for mode in args.modes:
                    obs, info = env.reset(seed=seed)
                    controller = PlannedController() if mode == 'planned' else Monitor(True)
                    if policy:
                        policy.reset()
                        policy.control = controller
                    trace, frames = [], []
                    wall_steps = pin_wall_steps = 0
                    action_times = []
                    crossed = mouth = False
                    while True:
                        done = info['true_success'] or info['step'] >= env.max_steps
                        if args.gifs and (info['step']%2==0 or done):
                            im = Image.new('RGB',(256,324),'#152238')
                            im.paste(Image.fromarray(obs['rgb']).resize((256,256),Image.Resampling.NEAREST))
                            draw = ImageDraw.Draw(im)
                            draw.text((5,260),f'{split} {seed} {mode} {args.input}',fill='white')
                            draw.text((5,277),f'{info["step"]}/200 {getattr(controller,"phase","B")} d={info["centroid_err"]:.3f}',fill='white')
                            draw.text((5,294),f'yaw={np.degrees(info["yaw_err"]):.1f} success={info["true_success"]}',fill='white')
                            frames.append(im)
                        state = dict(info, in_dock_zone=info['centroid_err']<.020 and info['yaw_err']<.17)
                        started = time.perf_counter()
                        action = np.zeros(2) if done else controller.act(state) if args.input=='oracle' else policy.act(obs['rgb'],obs['proprio'])
                        if not done:
                            action_times.append(time.perf_counter()-started)
                        assert np.isfinite(action).all() and np.max(np.abs(action)) <= 1
                        wall = pinwall = False
                        for contact in env.data.contact:
                            a,b = int(contact.geom1),int(contact.geom2)
                            names = [env.model.geom(a).name,env.model.geom(b).name]
                            wall |= (a in env._block_geom_ids and b in env._dock_wall_geom_ids) or (b in env._block_geom_ids and a in env._dock_wall_geom_ids)
                            pinwall |= 'ee_pin' in names and any(n.startswith('dock_') and n in ['dock_back','dock_top','dock_bot'] for n in names)
                        wall_steps += int(wall)
                        pin_wall_steps += int(pinwall)
                        _,_,front,side = coords(info)
                        crossed |= front >= .045
                        mouth |= .055<=front<=.23 and abs(side)<=.055
                        trace.append(dict(step=info['step'],front=front,side=side,
                            distance=info['centroid_err'],yaw=info['yaw_err'],success=int(info['true_success']),
                            phase=getattr(controller,'phase','B'),wall=int(wall),pin_wall=int(pinwall),
                            pin_x=info['ee_pos'][0],pin_y=info['ee_pos'][1],
                            block_x=info['block_pos'][0],block_y=info['block_pos'][1],
                            action_x=action[0],action_y=action[1],
                            contact=str(getattr(controller,'contact',None))))
                        if done:
                            break
                        obs,_,_,_,info = env.step(action)
                    result = dict(group=group,split=split,seed=seed,mode=mode,input=args.input,
                        success=int(info['true_success']),steps=info['step'],distance=info['centroid_err'],
                        yaw_deg=np.degrees(info['yaw_err']),crossed=int(crossed),mouth=int(mouth),
                        wall_steps=wall_steps,pin_wall_steps=pin_wall_steps,
                        mean_action_ms=1000*np.mean(action_times),max_action_ms=1000*max(action_times))
                    rows.append(result)
                    with (out/'results.csv').open('w') as stream:
                        writer=csv.DictWriter(stream,fieldnames=list(result));writer.writeheader();writer.writerows(rows)
                    with (out/'traces'/f'{split}-{seed}-{mode}.csv').open('w') as stream:
                        writer=csv.DictWriter(stream,fieldnames=list(trace[0]));writer.writeheader();writer.writerows(trace)
                    if frames:
                        frames[0].save(out/f'{split}-{seed}-{mode}.gif',save_all=True,
                            append_images=frames[1:],duration=100,loop=0)
                    print(json.dumps(result),flush=True)
        env.close()
    summary = {}
    for group in args.groups:
        for mode in args.modes:
            runs=[r for r in rows if r['group']==group and r['mode']==mode]
            summary[f'{group}/{mode}']=dict(total=len(runs),success=sum(r['success'] for r in runs))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__ == '__main__':
    main()
