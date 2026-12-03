"""Paired test of the progress measure on v2's existing wall-detour phases."""
import argparse
import csv
from collections import deque
from pathlib import Path
import numpy as np
from submission.recovery import RecoveryController
from shifts import StressEnv


def coords(info):
    yaw = info['target_yaw']
    u = np.array([np.cos(yaw),np.sin(yaw)])
    v = np.array([-u[1],u[0]])
    delta = info['block_pos'] - info['target_pos']
    return u,v,delta@u,delta@v


def waypoint(info,staged):
    if not staged or info['in_dock_zone']:
        return None
    u,v,f,s = coords(info)
    dock = info['target_pos']
    if f<.045 and abs(s)>.088:
        return dock+.13*u+np.sign(s)*max(.15,abs(s))*v
    if f<-.055:
        return dock-.10*u+(1 if s>=0 else -1)*.19*v
    return None


class Monitor:
    def __init__(self,modified):
        self.base = RecoveryController(12)
        self.modified = modified
        self.last = None
        self.history = deque(maxlen=30)
        self.adjustment = 0.
        self.detour_steps = self.switches = self.progress_switches = 0

    def act(self,info):
        b = info['block_pos']
        cost = np.linalg.norm(b-info['target_pos'])+.055*info['yaw_err']
        base = self.base
        prev_mode = base.staged
        goal = waypoint(info,base.staged)
        self.detour_steps += int(goal is not None)
        gain = 0.
        if self.last is not None:
            pos,prev_cost,prev_goal = self.last
            if prev_goal is not None:
                # Use the waypoint actually commanded before this motion.
                gain = np.linalg.norm(pos-prev_goal)-np.linalg.norm(b-prev_goal)
                self.adjustment += -gain - (cost-prev_cost)
        self.history.append(gain)
        if self.modified:
            score = cost+self.adjustment
            if score < base.best-.009:
                base.best,base.stalled = score,0
            else:
                base.stalled += 1
            if base.stalled>=base.limit:
                base.staged = not base.staged
                base.restart()
            cmd = base.control.act(info)
        else:
            cmd = base.act(info)
        if prev_mode!=base.staged:
            self.switches += 1
            self.progress_switches += int(prev_mode and goal is not None and sum(self.history)>.009)
            self.adjustment = 0.
            self.history.clear()
        self.last = b.copy(),cost,waypoint(info,base.staged)
        return cmd


def choose(env,band,behind):
    for seed in range(band,band+100):
        obs,i = env.reset(seed=seed)
        if (coords(i)[2]<0)==behind:
            return seed
    raise RuntimeError(f"No matching layout at {band}")


def run(env,policy,seed,modified,privileged=False):
    obs,i = env.reset(seed=seed)
    control = Monitor(modified)
    if not privileged:
        policy.reset()
        policy.control = control
    crossed = mouth = False
    while True:
        action = control.act(i) if privileged else policy.act(obs['rgb'],obs['proprio'])
        obs,_,terminated,truncated,i = env.step(action)
        _,_,f,s = coords(i)
        crossed |= f>=.045
        mouth |= .055<=f<=.23 and abs(s)<=.055
        if terminated or truncated:
            return [int(crossed),int(mouth),int(i['true_success']),control.detour_steps,
                    control.switches,control.progress_switches]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('shard',type=int)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    shard = args.shard
    policy = None
    if not args.check:
        from submission.keypoints import LandmarkPolicy
        policy = LandmarkPolicy('runs/v2/landmarks-24.pt',12)
    path = Path('runs/v2')/f'{"check" if args.check else "paired"}-{shard}.csv'
    with path.open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['group','split','seed','variant','crossed','mouth','success','detour_steps','switches','progress_switches'])
        for split in (('id','physics') if args.check else ('id','physics','visual','combined')):
            env=StressEnv(split)
            if args.check:
                env.render=lambda:None
            groups = ['original32'] if args.check else ['confirmation','behind','front']
            for group in groups:
                if group in ('behind','front') and split not in ('id','physics'):
                    continue
                count = {'confirmation':64,'behind':32,'front':32,'original32':16}[group]
                for n in range(shard,count,4):
                    if group=='confirmation':
                        seed=32000+n
                    else:
                        first={'behind':920000,'front':930000,'original32':81000}[group]
                        band = first+100*(n+count*int(split=='physics'))
                        seed = choose(env,band,group!='front')
                    for variant in (['A'] if group in ('confirmation','original32') else ['A','B']):
                        row=run(env,policy,seed,variant=='B',args.check)
                        writer.writerow([group,split,seed,variant,*row])
                        f.flush()
            env.close()


if __name__=='__main__':
    main()
