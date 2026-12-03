"""Switch on the first frame where the estimated block center reaches staging."""
import argparse
import csv
import torch
from hierarchy.control import OUT, Experiment, geometry, features, push_command, final_command, landmarks


def inside(s):
    return abs(s[0]-.16)<=.015 and abs(s[1])<=.015


@torch.inference_mode()
def episode(exp, seed, truth_gate=False):
    obs, info = exp.env.reset(seed=seed)
    repeat = 0
    handed = -1
    truth_first = -1
    truth_at_switch = 0
    while True:
        t = info['step']
        pin = obs['proprio']
        true_inside = inside(geometry(landmarks(info),pin))
        if handed<0 and true_inside and truth_first<0:
            truth_first = t
        if repeat==0 or (handed<0 and (not truth_gate or true_inside)):
            points = exp.estimate(obs)
            state = geometry(points,pin)
        if handed<0 and (true_inside if truth_gate else inside(state)):
            handed = t
            truth_at_switch = int(true_inside)
            repeat = 0
        if repeat==0:
            macro_points = points
            stage = int(handed>=0)
            dist,_ = exp.heads[stage](features(state,200-t).cuda())
            action = int((dist.probs if stage else dist.probs[:8]).argmax())
            repeat = 4 if stage else 10
        command = final_command if handed>=0 else push_command
        obs,_,done,_,info = exp.env.step(command(macro_points,pin,action))
        repeat -= 1
        if done:
            if handed<0 and truth_first<0 and inside(geometry(landmarks(info),obs['proprio'])):
                truth_first = info['step']
            return seed,truth_first,handed,truth_at_switch,int(info['true_success'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--truth-gate", action="store_true")
    truth_gate = parser.parse_args().truth_gate
    exp = Experiment()
    for head,weights in zip(exp.heads,torch.load(OUT/'joint.pt',weights_only=True)):
        head.load_state_dict(weights)
        head.eval()
    try:
        filename = 'first-entry-truth.csv' if truth_gate else 'first-entry.csv'
        with (OUT/filename).open('w') as f:
            w = csv.writer(f)
            w.writerow(['seed','first_true_entry_before_switch','switch_step','true_inside_at_switch','success'])
            for seed in range(720000,720064):
                w.writerow(episode(exp,seed,truth_gate))
                f.flush()
    finally:
        exp.env.close()


if __name__=='__main__':
    main()
