"""B with a local pin detour only when a wall blocks re-contact."""
import csv
from collections import deque
from pathlib import Path
import numpy as np
from evaluate import Monitor, coords, waypoint
from shifts import StressEnv
from submission.controller import unit
from submission.geometry import clear, escape, free, path
from submission.planned import block_obstacles, dock_obstacles, PIN_RADIUS
from submission.keypoints import LandmarkPolicy


class PinDetour:
    def __init__(self):
        self.base = Monitor(True)
        self.recent = deque(maxlen=7)
        self.route = []
        self.remaining = 0
        self.cooldown = 0
        self.starts = []

    def act(self,i):
        pin,b = i['ee_pos'],i['block_pos']
        self.recent.append((pin.copy(),b.copy()))
        self.cooldown = max(0,self.cooldown-1)
        if i['in_dock_zone']:
            self.route.clear()
        if not self.route:
            cmd = self.base.act(i)
            if (self.cooldown or len(self.recent)<7 or np.linalg.norm(cmd)<.15
                    or np.linalg.norm(pin-self.recent[0][0])>.009
                    or np.linalg.norm(b-self.recent[0][1])>.006):
                return cmd
            wall = dock_obstacles(i,PIN_RADIUS+.005)
            if clear(pin,pin+.07*unit(cmd),wall):
                return cmd
            block = block_obstacles(i,PIN_RADIUS+.002)
            if any(box.contains(pin) for box in block):
                return cmd
            u,v,f,s = coords(i)
            staged = self.base.base.staged
            goal = waypoint(i,staged)
            if goal is None:
                aligned = abs(s)<(.034 if staged else .035) and i['yaw_err']<(.45 if staged else .4)
                goal = i['target_pos'] if aligned and (staged or f>-.025) else i['target_pos']+(.13 if staged else .15)*u
            d=unit(goal-b) if np.linalg.norm(goal-b)>.025 else -u
            tangent=np.array([-d[1],d[0]])
            yaw=i['target_yaw']-i['block_yaw']
            yaw=np.arctan2(np.sin(yaw),np.cos(yaw))
            shift=-.053*np.tanh(2.5*yaw) if staged else -.045*np.clip(yaw/.7,-1,1)
            obstacles=wall+block
            start=pin
            prefix=[]
            if not free(start,obstacles):
                start=escape(pin,obstacles)
                if start is None or not clear(pin,start,dock_obstacles(i,0)):
                    return cmd
                prefix=[start]
            for length in (.115,.085):
                target=b-length*d+shift*tangent
                route=path(start,target,obstacles)
                if route is not None:
                    self.route=prefix+route[1:]
                    self.remaining=30
                    self.starts.append(self.step)
                    break
            if not self.route:
                self.cooldown=6
                return cmd
        while self.route and np.linalg.norm(self.route[0]-pin)<.007:
            self.route.pop(0)
        if not self.route or self.remaining<=0:
            self.route.clear()
            self.cooldown=8
            return self.base.act(i)
        self.remaining-=1
        return np.clip(13*(self.route[0]-pin),-.85,.85)


def main():
    root=Path('runs/v2')
    rows=list(csv.DictReader((root/'replays/results.csv').open()))
    kinds={r['seed']:r['kind'] for r in csv.DictReader((root/'b_diagnostics/failure_summary.csv').open())}
    policy=LandmarkPolicy(root/'landmarks-24.pt',12)
    out=Path('pin_detour/paired.csv')
    with out.open('w') as stream:
        writer=csv.writer(stream)
        writer.writerow(['seed','split','baseline_group','old_success','success','old_mouth','mouth','triggers','contact_within_30_after_trigger','contact_in_last_30','steps'])
        for split in ('id','physics'):
            env=StressEnv(split)
            try:
                for r in rows:
                    if r['split']!=split:continue
                    obs,info=env.reset(seed=int(r['seed']))
                    policy.reset()
                    control=PinDetour()
                    policy.control=control
                    contacts=[]
                    mouth=False
                    while True:
                        control.step=info['step']
                        action=policy.act(obs['rgb'],obs['proprio'])
                        obs,_,done,tr,info=env.step(action)
                        contacts.append(bool(info['in_contact']))
                        _,_,f,s=coords(info)
                        mouth |= .055<=f<=.23 and abs(s)<=.055
                        if done or tr:break
                    writer.writerow([r['seed'],split,kinds.get(r['seed'],'success'),r['success'],int(info['true_success']),r['mouth'],int(mouth),len(control.starts),int(any(any(contacts[t:t+30]) for t in control.starts)),int(any(contacts[-30:])),len(contacts)])
                    stream.flush()
            finally:
                env.close()


if __name__=='__main__':main()
