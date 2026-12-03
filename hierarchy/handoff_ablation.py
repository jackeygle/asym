"""Paired simulator-only interventions at the nearest visited staging position."""
import csv
import mujoco
import numpy as np
import torch
from hierarchy.control import OUT, Experiment, geometry, features, push_command, final_command
from hierarchy.vision import direction, yaw_to_quat


@torch.inference_mode()
def run():
    exp = Experiment()
    env = exp.env
    for head,weights in zip(exp.heads,torch.load(OUT/'joint.pt',weights_only=True)):
        head.load_state_dict(weights)
        head.eval()
    with (OUT/'handoff-branches.csv').open() as f:
        selected = [r for r in csv.DictReader(f) if r['criterion']=='position']
    assert len(selected)==64
    with (OUT/'handoff-interventions.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['seed','step','adjust','feasible','entered','success'])
        for row in selected:
            seed,when = int(row['seed']),int(row['step'])
            for variant in ['original','yaw','pin','xy','all']:
                obs,i = env.reset(seed=seed)
                for _ in range(0,when,10):
                    pts = exp.estimate(obs)
                    d,_ = exp.heads[0](features(geometry(pts,obs['proprio']),200-i['step']).cuda())
                    a = int(d.probs.argmax())
                    for _ in range(10):
                        obs,_,_,_,i = env.step(push_command(pts,obs['proprio'],a))
                u = direction(env.target_yaw)
                adr = env._target_qpos_adr
                b = env.data.qpos[adr:adr+2]
                pin_idx = [env._ee_x_qpos,env._ee_y_qpos]
                if variant in ('xy','all'):
                    shift = env.target_pos+.16*u-b
                    env.data.qpos[pin_idx] += shift
                    b[:] += shift
                if variant in ('yaw','all'):
                    env.data.qpos[adr+3:adr+7] = yaw_to_quat(env.target_yaw)
                if variant in ('pin','all'):
                    env.data.qpos[pin_idx] = b+.08*u
                if variant!="original":
                    mujoco.mj_forward(env.model,env.data)
                feasible = (np.abs(env.data.qpos[pin_idx]).max()<=.295 and
                            all(c.dist>=-.003 for c in env.data.contact))
                if variant!='original' and not feasible:
                    writer.writerow([seed,when,variant,0,'',''])
                    continue
                obs,i = env._get_obs(),env._get_info()
                done = entered = False
                while not done:
                    pts = exp.estimate(obs)
                    d,_ = exp.heads[1](features(geometry(pts,obs['proprio']),200-i['step']).cuda())
                    cmd = final_command(pts,obs['proprio'],int(d.probs.argmax()))
                    for _ in range(4):
                        obs,_,done,_,i = env.step(cmd)
                        entered |= i['in_dock_zone']
                        if done:
                            break
                writer.writerow([seed,when,variant,int(feasible),int(entered),int(i['true_success'])])
            f.flush()
    env.close()


if __name__=='__main__':
    run()
