"""Predict two oriented landmarks per object with a narrow ResNet-18."""
from pathlib import Path
import json
import mujoco
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from asym_dock import make_env
from asym_dock.scene import CAM_NOMINAL_POS, CAM_NOMINAL_FOVY, yaw_to_quat

OUT = Path("hierarchy")
ARM = .048


def direction(angle):
    return np.array([np.cos(angle), np.sin(angle)])


def landmarks(info):
    b, g = info["block_pos"], info["target_pos"]
    return np.array([b, b + ARM*direction(info["block_yaw"]), g,
                     g + ARM*direction(info["target_yaw"])], dtype=np.float32)


def stageset(env, rng, distance, spread):
    u = direction(env.target_yaw)
    v = np.array([-u[1], u[0]])
    b = env.target_pos + distance*u + rng.uniform(-spread, spread)*v
    angle = env.target_yaw + rng.uniform(-12,12)*spread
    pin = np.clip(b + rng.uniform(.066,.095)*u + rng.uniform(-spread,spread)*v,-.29,.29)
    adr = env._target_qpos_adr
    env.data.qpos[adr:adr+2] = b
    env.data.qpos[adr+3:adr+7] = yaw_to_quat(angle)
    env.data.qpos[[env._ee_x_qpos, env._ee_y_qpos]] = pin
    env.data.qvel[env._target_dof_adr:env._target_dof_adr+2] = rng.uniform(-spread,spread,2)
    mujoco.mj_forward(env.model, env.data)
    return env._get_obs(), env._get_info()


class Block(nn.Module):
    def __init__(self, a, b, stride):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(a,b,3,stride,1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),
                                  nn.Conv2d(b,b,3,1,1,bias=False),nn.BatchNorm2d(b))
        self.skip = nn.Identity() if a==b else nn.Sequential(nn.Conv2d(a,b,1,stride,bias=False),nn.BatchNorm2d(b))

    def forward(self,x):
        return F.relu(self.body(x)+self.skip(x))


class Vision(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3,16,5,2,2,bias=False),nn.BatchNorm2d(16),nn.ReLU())
        layers = []
        prev = 16
        for width in [16,24,32,48]:
            layers.append(nn.Sequential(Block(prev,width,1 if prev==width else 2),Block(width,width,1)))
            prev = width
        self.layers = nn.ModuleList(layers)
        self.head = nn.Sequential(nn.Conv2d(120,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,4,1))
        # World coordinates on the two object planes for each heatmap cell.
        axis = (torch.arange(64)*2-63.5)/ (64/np.tan(np.deg2rad(CAM_NOMINAL_FOVY/2)))
        y,x = torch.meshgrid(-axis,axis,indexing="ij")
        z = torch.tensor(CAM_NOMINAL_POS,dtype=torch.float)
        z = z/z.norm()
        right = torch.tensor([1.,0.,0.])
        ray = x[...,None]*right + y[...,None]*torch.linalg.cross(z,right)-z
        grids = []
        for height in [.03,.03,.002,.002]:
            grids.append(torch.tensor(CAM_NOMINAL_POS[:2],dtype=torch.float) +
                         ((height-CAM_NOMINAL_POS[2])/ray[...,2:])*ray[...,:2])
        self.register_buffer("grid",torch.stack(grids).reshape(4,-1,2))

    def forward(self,rgb):
        x = self.stem(rgb.permute(0,3,1,2).float()/255.)
        maps = []
        for layer in self.layers:
            x = layer(x)
            maps.append(F.interpolate(x,size=(64,64),mode="bilinear",align_corners=False))
        logits = self.head(torch.cat(maps,1)).flatten(2)
        return (logits.softmax(-1)[...,None]*self.grid).sum(-2), logits


def dataset(env,start,n):
    images,labels = [],[]
    for seed in range(start,start+n):
        obs,i = env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        if seed%3:
            obs,i = stageset(env,rng,rng.uniform(.015,.18),rng.uniform(.005,.045))
        if seed%4==0:
            for _ in range(5):
                obs,_,_,_,i = env.step(rng.uniform(-1,1,2))
        images.append(obs["rgb"].copy())
        labels.append(landmarks(i))
    return torch.as_tensor(np.stack(images)),torch.as_tensor(np.stack(labels))


def errors(pred,truth):
    def relative(p):
        b,bt,g,gt = p.unbind(1)
        u = F.normalize(gt-g)
        v = torch.stack([-u[:,1],u[:,0]],1)
        angle = torch.atan2(((bt-b)*v).sum(1),((bt-b)*u).sum(1))
        return torch.stack([((b-g)*u).sum(1),((b-g)*v).sum(1),angle],1)
    e = relative(pred)-relative(truth)
    e[:,2] = torch.atan2(e[:,2].sin(),e[:,2].cos()).rad2deg()
    e[:,:2] *= 100
    return e.abs().quantile(.95,dim=0).tolist()


def main():
    torch.manual_seed(73)
    env = make_env(domain_rand=True,max_steps=200)
    images,labels = dataset(env,510000,3072)
    vi,vt = dataset(env,610000,384)
    env.close()
    model = Vision().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.001)
    best = float("inf")
    for epoch in range(28):
        model.train()
        for idx in torch.randperm(len(labels)).split(32):
            target = labels[idx].cuda()
            pred, logits = model(images[idx].cuda())
            target_heat = (-((model.grid-target[:,:,None,:])**2).sum(-1)/(.012**2*2)).softmax(-1)
            loss = -(target_heat*logits.log_softmax(-1)).sum(-1).mean() + 30*F.l1_loss(pred,target)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(x.cuda())[0].cpu() for x in vi.split(32)])
        err = errors(pred,vt)
        score = sum(err[:2])+err[2]/10
        if score < best:
            best = score
            torch.save(model.state_dict(),OUT/"vision.pt")
            (OUT/"vision_metrics.json").write_text(json.dumps({"validation_seeds":384,"p95_long_cm_lat_cm_angle_deg":err}))
        print(epoch,err,flush=True)


if __name__=="__main__":
    main()
