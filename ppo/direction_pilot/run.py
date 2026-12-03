"""Small paired PPO experiment on the built-in nominal front starts."""
import csv
from pathlib import Path
import numpy as np
import torch
from asym_dock.scene import BLOCK_X_MIN, BLOCK_Y_MIN, PIN_RADIUS
from ppo.train import Policy, make_env, rollout, update

OUT = Path(__file__).resolve().parent
VERTICES = np.array([[0,0],[.16,0],[.16,.036],[.036,.036],[.036,.10],[0,.10]]) + [BLOCK_X_MIN,BLOCK_Y_MIN]

def direction(i):
    delta = i['target_pos'] - i['block_pos']
    return delta / max(1e-8, np.linalg.norm(delta))

def distance(i, mode):
    target = i['block_pos']
    if mode == 'rear':
        u = direction(i)
        c,s = np.cos(i['block_yaw']),np.sin(i['block_yaw'])
        extent = max((VERTICES @ np.array([[c,s],[-s,c]])) @ (-u))
        target = target - (extent + PIN_RADIUS + .01)*u
    return np.linalg.norm(i['ee_pos']-target)

class Experiment:
    def __init__(self,env,mode):
        self.env,self.mode=env,mode
    def reset(self,seed):
        obs,self.prev=self.env.reset(seed=seed)
        self.bonus=[]
        self.first=None
        self.rear=self.pushed=False
        return obs,self.prev
    def step(self,a):
        obs,r,d,t,i=self.env.step(a)
        self.bonus.append(np.clip(4*(distance(self.prev,self.mode)-distance(i,self.mode)),-.05,.05) if self.first is None else 0.)
        if self.first is None and i['in_contact']:
            self.first=self.prev['block_pos'].copy()
            self.u=direction(self.prev)
            self.rear=(i['ee_pos']-i['block_pos'])@self.u < 0
        if self.first is not None:
            self.pushed |= (i['block_pos']-self.first)@self.u >= .03
        self.prev=i
        return obs,r,d,t,i

def main():
    torch.set_num_threads(1)
    rows=[]
    for mode in ('center','rear'):
        torch.manual_seed(42)
        rng=np.random.default_rng(42)
        net=Policy()
        opt=torch.optim.Adam(net.parameters(),lr=.0003)
        env=Experiment(make_env(domain_rand=False,max_steps=64),mode)
        try:
            for k in range(4):
                batch=[]
                for j in range(4):
                    traj,_=rollout(env,net,610000+4*k+j)
                    batch.append([(*row[:5],row[5]+bonus,row[6]) for row,bonus in zip(traj,env.bonus,strict=True)])
                update(net,opt,batch,rng)
                print(mode,'trained',4*(k+1),flush=True)
            torch.save(net.state_dict(),OUT/(mode+'.pt'))
            net.eval()
            for seed in range(620000,620016):
                traj,info=rollout(env,net,seed,deterministic=True)
                rows.append(dict(mode=mode,seed=seed,contact=int(env.first is not None),rear=int(env.rear),push3cm=int(env.pushed),success=int(info['true_success']),actions=len({tuple(row[2][0].tolist()) for row in traj})))
            print(mode,{key:sum(r[key] for r in rows if r['mode']==mode) for key in ['contact','rear','push3cm','success']},flush=True)
            with (OUT/'results.csv').open('w') as f:
                w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        finally:
            env.env.close()
if __name__=='__main__':main()
