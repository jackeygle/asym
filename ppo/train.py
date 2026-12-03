"""One RGB/proprio PPO policy, trained from original randomized resets."""
import csv
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.distributions import Categorical
from asym_dock import make_env

OUT=Path('ppo')
class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.image=nn.Sequential(nn.Conv2d(3,16,5,3),nn.ReLU(),nn.Conv2d(16,24,3,2),nn.ReLU(),
                                 nn.Conv2d(24,32,3,2),nn.ReLU(),nn.AdaptiveAvgPool2d(4),nn.Flatten(),
                                 nn.Linear(512,64),nn.ReLU())
        self.memory=nn.LSTM(68,64,batch_first=True)
        self.action=nn.Linear(64,22)
        self.value=nn.Linear(64,1)
        nn.init.orthogonal_(self.action.weight,.01)
        nn.init.zeros_(self.action.bias)

    def forward(self,img,prop,h):
        features=self.image(img.permute(0,3,1,2).float()/255.)
        x=torch.cat((features,prop),dim=-1)
        y,h=self.memory(x[None],h)
        return Categorical(logits=self.action(y[0]).reshape(-1,2,11)),self.value(y[0]).flatten(),h


def rollout(env,net,seed,preview=False,deterministic=False):
    obs,i=env.reset(seed=seed)
    frames=[]
    traj=[]
    device=next(net.parameters()).device
    h=None
    with torch.no_grad():
        while True:
            if preview: frames.append(obs['rgb'].copy())
            image=torch.as_tensor(obs['rgb'],device=device)[None]
            prop=torch.as_tensor(obs['proprio'],dtype=torch.float32,device=device)[None]
            dist,v,next_h=net(image,prop,h)
            ids=dist.probs.argmax(-1) if preview or deterministic else dist.sample()
            action=(ids[0].cpu().numpy()-5)/5
            obs2,_,done,tr,i2=env.step(action)
            reward=(8*(i['centroid_err']-i2['centroid_err'])+i['yaw_err']-i2['yaw_err']
                    +.08*(i2['settled_steps']-i['settled_steps'])+5*int(i2['true_success'])-.002)
            traj.append((image,prop,ids,dist.log_prob(ids).sum().item(),v.item(),reward,h))
            h=next_h
            obs,i=obs2,i2
            if done or tr:break
    if preview:
        frames.append(obs['rgb'].copy())
        panels=[]
        for t,frame in enumerate(frames):
            im=Image.new('RGB',(256,278),'white')
            im.paste(Image.fromarray(frame).resize((256,256)),(0,0))
            ImageDraw.Draw(im).text((4,260),f'Seed {seed}   Step {t}/{len(traj)}',fill='black')
            panels.append(im)
        panels[0].save(OUT/f'seed-{seed}.gif',save_all=True,append_images=panels[1:],duration=50,loop=0)
    return traj,i


def update(net,opt,episodes,rng):
    chunks=[]
    for traj in episodes:
        vs=np.array([row[4] for row in traj])
        adv=np.zeros_like(vs)
        nv=trace=0.
        for t in reversed(range(len(vs))):
            trace=traj[t][5]+.99*nv-vs[t]+.99*.95*trace
            adv[t]=trace
            nv=vs[t]
        for t in range(0,len(vs),32):
            chunks.append((traj[t:t+32],adv[t:t+32],(adv+vs)[t:t+32]))
    all_adv=np.concatenate([a for _,a,_ in chunks])
    for _ in range(3):
        for j in rng.permutation(len(chunks)):
            seq,adv,ret=chunks[j]
            image,prop,ids,old,*_=zip(*seq)
            dist,v,_=net(torch.cat(image),torch.cat(prop),seq[0][-1])
            ratio=(dist.log_prob(torch.cat(ids)).sum(-1)-v.new_tensor(old)).exp()
            a=v.new_tensor((adv-all_adv.mean())/(all_adv.std()+1e-6))
            loss=(-torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a)+.5*(v-v.new_tensor(ret)).square()-.008*dist.entropy().sum(-1)).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),.5)
            opt.step()


def main():
    torch.manual_seed(42)
    rng=np.random.default_rng(42)
    net=Policy().cuda()
    opt=torch.optim.Adam(net.parameters(),lr=.0003)
    env=make_env(domain_rand=True,max_steps=200)
    print(torch.cuda.get_device_name(),flush=True)
    for k in range(4):
        episodes=[rollout(env,net,305000+4*k+j)[0] for j in range(4)]
        update(net,opt,episodes,rng)
        print('update',k+1,'episodes',(k+1)*4,flush=True)
    torch.save(net.state_dict(),OUT/'pilot.pt')
    with (OUT/'preview.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['seed','steps','ever_in_zone','success'])
        for seed in range(309000,309003):
            traj,i=rollout(env,net,seed,True)
            writer.writerow([seed,len(traj),int(i['ever_in_zone']),int(i['true_success'])])
            f.flush()
    env.close()


if __name__=='__main__':main()
