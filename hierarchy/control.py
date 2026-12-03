"""One-way skill handoff with teacher-labelled push macros and PPO."""
import argparse
import csv
from contextlib import contextmanager
import mujoco
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from hierarchy.vision import OUT, Vision, direction, landmarks, stageset
from asym_dock import make_env


def unit(v):
    return v / max(np.linalg.norm(v),1e-6)


def perp(v):
    return np.array([-v[1],v[0]])


def geometry(points,pin):
    b,bt,g,gt = points
    u = unit(gt-g)
    v = perp(u)
    axis = unit(bt-b)
    delta = b-g
    xy = pin[:2]-b
    return np.array([delta@u,delta@v,axis@u,axis@v,xy@u,xy@v,pin[2:]@u,pin[2:]@v],np.float32)


def ready(s):
    return abs(s[0]-.16)<=.015 and abs(s[1])<=.015 and s[2]>=np.cos(np.deg2rad(15)) and s[4]>=.035


@contextmanager
def no_render(env):
    old = env._get_obs
    env._get_obs = lambda: {"proprio":np.concatenate(env._ee_state())}
    try:
        yield
    finally:
        env._get_obs = old


def push_command(points,pin,choice):
    b,bt,g,gt = points
    target = g+.16*unit(gt-g)
    direct = unit(target-b)
    # Eight contact choices, including offsets for applying torque.
    angle = [0,0,0,.7,-.7,1.4,-1.4,np.pi][choice]
    d = np.cos(angle)*direct + np.sin(angle)*perp(direct)
    lateral = [0,.032,-.032,.02,-.02,.024,-.024,0][choice]
    tangent = perp(d)
    offset = pin[:2]-b
    across = offset@tangent
    behind = offset@d
    if behind>-.04 and (abs(across-lateral)>.025 or behind>.035):
        sign = 1 if across>=0 else -1
        waypoint = b-.075*d+sign*.085*tangent
        if behind>.025 and abs(across)<.075:
            waypoint = b+behind*d+sign*.09*tangent
    elif abs(across-lateral)>.023 or behind<-.09:
        waypoint = b-.076*d+lateral*tangent
    else:
        waypoint = b+.035*d+lateral*tangent
    return np.clip((waypoint-pin[:2])*19,-.85,.85)


class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(9,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        self.actor = nn.Linear(64,9)
        self.value = nn.Linear(64,1)

    def forward(self,x):
        h = self.body(x)
        return Categorical(logits=self.actor(h)),self.value(h).squeeze(-1)


def features(s,remaining):
    return torch.tensor([*(s*np.array([5,8,1,1,8,8,2,2])),remaining/200],dtype=torch.float32)


def final_command(points,pin,choice):
    # A two-dimensional velocity in the dock frame, held for at most 4 steps.
    u = unit(points[3]-points[2])
    scale = np.clip(np.linalg.norm(points[0]-points[2])/.10,.30,1.)
    return scale*((choice//3-1)*.52*u+(choice%3-1)*.35*perp(u))


def potential(i,stage):
    b = i["block_pos"]
    goal = i["target_pos"].copy()
    if stage==1:
        goal += .16*direction(i["target_yaw"])
    behind = b+.075*unit(b-goal)
    return -10*np.linalg.norm(b-goal)-.55*i["yaw_err"]-2*np.linalg.norm(i["ee_pos"]-behind)


def teacher(env,i):
    state_type = mujoco.mjtState.mjSTATE_INTEGRATION
    snapshot = np.empty(mujoco.mj_stateSize(env.model,state_type))
    mujoco.mj_getState(env.model,env.data,snapshot,state_type)
    saved = env._step_count,env._settled_steps,env._ever_in_zone,env._v_cmd.copy()
    scores = []
    with no_render(env):
        for choice in range(8):
            sample = i
            for _ in range(min(25,200-saved[0])):
                pos = np.concatenate(env._ee_state())
                _,_,done,_,sample = env.step(push_command(landmarks(sample),pos,choice))
                if done:
                    break
            scores.append(potential(sample,1))
            mujoco.mj_setState(env.model,env.data,snapshot,state_type)
            mujoco.mj_forward(env.model,env.data)
            env._step_count,env._settled_steps,env._ever_in_zone,cmd = saved
            env._v_cmd[:] = cmd
    return int(np.argmax(scores))


def advantage_update(head,opt,episodes):
    records = []
    for traj in episodes:
        adv = nv = 0.
        for x,a,lp,v,r,steps in reversed(traj):
            discount = .995**steps
            adv = r+discount*nv-v+discount*.95*adv
            records.append((x,a,lp,adv,adv+v))
            nv = v
    if len(records)<2:
        return
    x,a,old,adv,ret = zip(*records)
    x = torch.stack(x).cuda()
    a,old,adv,ret = [torch.as_tensor(z,device="cuda") for z in (a,old,adv,ret)]
    adv = (adv-adv.mean())/(adv.std()+1e-6)
    for _ in range(4):
        for idx in torch.randperm(len(a),device="cuda").split(128):
            d,v = head(x[idx])
            ratio = (d.log_prob(a[idx])-old[idx]).exp()
            loss = (-torch.minimum(ratio*adv[idx],ratio.clamp(.8,1.2)*adv[idx])+
                    .5*(v-ret[idx]).square()-.012*d.entropy()).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(),.5)
            opt.step()


class Experiment:
    def __init__(self):
        self.env = make_env(domain_rand=True,max_steps=200)
        self.vision = Vision().cuda().eval()
        self.vision.load_state_dict(torch.load(OUT/"vision.pt",weights_only=True))
        self.heads = [Heads().cuda() for _ in range(2)]
        self.opts = [torch.optim.Adam(h.parameters(),lr=.0007) for h in self.heads]

    @torch.no_grad()
    def estimate(self,obs):
        return self.vision(torch.as_tensor(obs["rgb"],device="cuda")[None])[0][0].cpu().numpy()

    @torch.no_grad()
    def episode(self,seed,mode,train_stage=0,spread=.024,rule=False,oracle=False):
        env = self.env
        obs,i = env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        stage = 1
        if mode=="near":
            distance = rng.uniform(.13,.17) if not train_stage else rng.uniform(min(.13,4*spread),min(.17,.05+4*spread))
            obs,i = stageset(env,rng,distance,spread)
            stage = 2
        traj = [[],[]]
        demos = []
        handoff = -1
        done = False
        ret_after = 0.
        while not done:
            points = landmarks(i) if oracle else self.estimate(obs)
            pin = obs["proprio"]
            s = geometry(points,pin)
            x = features(s,200-i["step"])
            d,v = self.heads[stage-1](x.cuda())
            a = int((d.sample() if train_stage==stage else d.probs.argmax()).item())
            if mode=="demo":
                label = teacher(env,i)
                demos.append((x,label))
                a = label if rng.random()<.75 else int(d.probs[:8].argmax())
            elif stage==1 and rule:
                a = 8 if ready(s) else int(d.probs[:8].argmax())
            if stage==1 and a==8:
                handoff = i["step"]
                traj[0].append([x,a,d.log_prob(torch.tensor(a,device="cuda")).item(),v.item(),0.,1])
                stage = 2
                continue
            before = potential(i,stage)
            start = i["step"]
            # Use proprioception on every servo tick, refresh image pose every macro.
            repeat = 10 if stage==1 else 4
            for _ in range(repeat):
                pin = obs["proprio"]
                cmd = push_command(points,pin,a) if stage==1 else final_command(points,pin,a)
                obs,_,done,_,i = env.step(cmd)
                if done:
                    break
            elapsed = i["step"]-start
            reward = potential(i,stage)-before-.001*elapsed+6*int(i["true_success"])
            if stage==2 and i["in_dock_zone"]:
                reward += .015*i["settled_steps"]
            traj[stage-1].append([x,a,d.log_prob(torch.tensor(a,device="cuda")).item(),v.item(),reward,elapsed])
            if stage==2 and handoff>=0:
                ret_after += .995**(start-handoff)*reward
        if handoff>=0:
            traj[0][-1][4] = ret_after
        return traj,demos,(seed,handoff,int(i["ever_in_zone"]),int(i["true_success"]))

    def train(self):
        for k in range(96):
            episodes = [self.episode(650000+4*k+j,"near",2,.006+.025*min(1,k/64))[0][1] for j in range(4)]
            advantage_update(self.heads[1],self.opts[1],episodes)
        torch.save(self.heads[1].state_dict(),OUT/"second.pt")
        print("stage two pretrained",flush=True)
        examples = []
        for j in range(96):
            examples.extend(self.episode(660000+j,"demo")[1])
            if j%8==7:
                x,y = zip(*examples)
                x,y = torch.stack(x).cuda(),torch.tensor(y,device="cuda")
                for _ in range(5):
                    for idx in torch.randperm(len(y),device="cuda").split(96):
                        d,_ = self.heads[0](x[idx])
                        loss = -d.log_prob(y[idx]).mean()
                        self.opts[0].zero_grad()
                        loss.backward()
                        self.opts[0].step()
        # Initialize the unseen handoff action to be explorable after imitation.
        with torch.no_grad():
            self.heads[0].actor.weight[8].zero_()
            self.heads[0].actor.bias[8] = self.heads[0].actor.bias[:8].mean()
        print("teacher imitation finished",flush=True)
        for k in range(48):
            stage = 1 if k%8<4 else 2
            episodes = [self.episode(670000+4*k+j,"joint",stage)[0][stage-1] for j in range(4)]
            advantage_update(self.heads[stage-1],self.opts[stage-1],episodes)
        torch.save([h.state_dict() for h in self.heads],OUT/"joint.pt")

    def evaluate(self):
        weights = torch.load(OUT/"joint.pt",weights_only=True)
        for h,w in zip(self.heads,weights):
            h.load_state_dict(w)
        with (OUT/"evaluation.csv").open("w") as f:
            w = csv.writer(f)
            w.writerow(["condition","seed","handoff_step","entered","success"])
            for name,base in [("pretrained_near",710000),("near",710000),("learned",720000),("fixed",720000),("oracle",720000),("heldout",730000)]:
                self.heads[1].load_state_dict(torch.load(OUT/"second.pt",weights_only=True) if name=="pretrained_near" else weights[1])
                for seed in range(base,base+64):
                    row = self.episode(seed,"near" if name.endswith("near") else "joint",rule=name=="fixed",oracle=name=="oracle")[2]
                    w.writerow([name,*row])
                    f.flush()
                print(name,"evaluated",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task",choices=["train","evaluate"])
    task = parser.parse_args().task
    torch.manual_seed(73)
    experiment = Experiment()
    try:
        getattr(experiment,task)()
    finally:
        experiment.env.close()
