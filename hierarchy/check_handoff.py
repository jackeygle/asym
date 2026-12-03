"""Diagnose controllable handoff states in the paired development episodes."""
import csv
from collections import Counter
import json
import numpy as np
import torch
from hierarchy.control import (OUT, Experiment, geometry, features, landmarks,
                               push_command, final_command, ready)


def errors(s):
    return [100 * abs(s[0]-.16), 100 * abs(s[1]),
            abs(np.degrees(np.arctan2(s[3],s[2]))), 100*s[4]]


def distance(row):
    return np.hypot(row['forward_cm'],row['lateral_cm'])


def violation(row):
    return max(0,row['forward_cm']/1.5-1,row['lateral_cm']/1.5-1,
               row['angle_deg']/15-1,(3.5-row['pin_out_cm'])/3.5)


@torch.inference_mode()
def diagnose(exp,seed):
    env = exp.env
    obs,i = env.reset(seed=seed)
    rows,actions,branches = [],[],[]
    contact = False
    done = False
    while not done:
        points = exp.estimate(obs)
        pin = obs['proprio']
        s = geometry(points,pin)
        true_s = geometry(landmarks(i),pin)
        d,_ = exp.heads[0](features(s,200-i['step']).cuda())
        a = int(d.probs.argmax())
        assert a != 8, (seed,i['step'])
        f,l,angle,p = errors(true_s)
        row = dict(seed=seed,step=i['step'],forward_cm=f,lateral_cm=l,angle_deg=angle,
                   pin_out_cm=p,visual_ready=int(ready(s)),true_ready=int(ready(true_s)),
                   action=a,handoff_prob=d.probs[8].item(),contact_before=int(contact))
        rows.append(row)
        for _ in range(10):
            cmd = push_command(points,obs['proprio'],a)
            actions.append(cmd.copy())
            obs,_,done,_,i = env.step(cmd)
            contact |= bool(i['in_contact'])
            if done:
                break
    baseline = int(i['true_success'])
    candidates = [r for r in rows if r['step']<=190]
    for criterion, key in [('position',distance),('all_conditions',violation)]:
        row = min(candidates,key=key)
        obs,i = env.reset(seed=seed)
        for cmd in actions[:row['step']]:
            obs,_,_,_,i = env.step(cmd)
        assert np.allclose(errors(geometry(landmarks(i),obs['proprio'])),
                           [row[k] for k in ('forward_cm','lateral_cm','angle_deg','pin_out_cm')],atol=.001)
        done = False
        entered = False
        while not done:
            points = exp.estimate(obs)
            s = geometry(points,obs['proprio'])
            d,_ = exp.heads[1](features(s,200-i['step']).cuda())
            a = int(d.probs.argmax())
            for _ in range(4):
                obs,_,done,_,i = env.step(final_command(points,obs['proprio'],a))
                entered |= bool(i['in_dock_zone'])
                if done:
                    break
        branches.append(dict(**row,criterion=criterion,entered=int(entered),success=int(i['true_success']),
                             baseline=baseline,ever_contact=int(contact)))
    return rows,branches


def main():
    exp = Experiment()
    for head,weights in zip(exp.heads,torch.load(OUT/'joint.pt',weights_only=True)):
        head.load_state_dict(weights)
        head.eval()
    try:
        with (OUT/'handoff-states.csv').open('w') as sf,(OUT/'handoff-branches.csv').open('w') as bf:
            for seed in range(720000,720064):
                rows,branches = diagnose(exp,seed)
                if seed==720000:
                    sw,bw = csv.DictWriter(sf,rows[0]),csv.DictWriter(bf,branches[0])
                    sw.writeheader()
                    bw.writeheader()
                sw.writerows(rows)
                bw.writerows(branches)
                sf.flush()
                bf.flush()
    finally:
        exp.env.close()


if __name__=='__main__':
    main()
