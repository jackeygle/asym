"""Octo frozen-feature transfer and matched random-initialization control."""
import csv
import json
from pathlib import Path
import time

from flax.serialization import msgpack_restore
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from asym_dock import make_env

jax.random.KeyArray = jax.Array
jax.tree_map = jax.tree_util.tree_map
from octo.model.octo_module import OctoModule

OUT = Path('dock_pilot')
OUT.mkdir(exist_ok=True)
cfg = json.loads(Path('weights/config.json').read_text())['model']
cfg['task_tokenizers'] = {}
model = OctoModule.create(**cfg)

def embed(mod, history):
    x = jax.image.resize(history.astype(jnp.float32), (*history.shape[:2],256,256,3),'linear')
    x = jnp.rint(x).astype(jnp.uint8)
    mask = jnp.ones(x.shape[:2], bool)
    obs = dict(image_primary=x, timestep_pad_mask=mask, pad_mask_dict={'image_primary':mask})
    tokens = mod.octo_transformer(obs, {'image_primary':jnp.zeros_like(x[:,0])}, mask, train=False)
    return tokens['readout_action'].tokens[:,-1,0,:]

@jax.jit
def encode(params, history):
    return model.apply({'params':params}, history, method=embed)

def head():
    return nn.Sequential(nn.Linear(388,256),nn.LayerNorm(256),nn.GELU(),nn.Linear(256,8),nn.Tanh())

def main():
    torch.set_num_threads(1)
    assert jax.devices()[0].platform=='gpu'
    data=np.load('../../data/demos.npz')
    ids,steps=data['episode_ids'],data['steps']
    episodes=np.random.default_rng(42).permutation(np.flatnonzero(data['episode_success']))
    train=np.isin(ids,episodes[16:])
    valid=np.isin(ids,episodes[:16])
    assert not set(range(852000,852012)).intersection(data['seeds'])
    rgb,proprio,actions=data['rgb'],data['proprio'],data['actions']
    prev=np.arange(len(ids))
    prev[1:]-=(ids[1:]==ids[:-1]).astype(int)
    targets=np.minimum(np.arange(len(ids))[:,None]+np.arange(4),len(ids)-1)
    # Replicate the final action when a training chunk reaches the episode boundary.
    for ep in episodes:
        ix=np.flatnonzero(ids==ep)
        targets[ix]=np.minimum(targets[ix],ix[-1])
    y=torch.tensor(actions[targets].reshape(-1,8),dtype=torch.float32)
    rows=[]
    for mode in ('pretrained','random'):
        if mode=='pretrained':
            p=msgpack_restore(Path('weights/checkpoint').read_bytes())
            params=jax.device_put({'octo_transformer':p['octo_transformer']})
            del p
        else:
            params=model.init(jax.random.PRNGKey(42),np.zeros((1,2,128,128,3),np.uint8),method=embed)['params']
        ix=np.flatnonzero(train|valid)
        features=np.zeros((len(ids),388),np.float32)
        for start in range(0,len(ix),8):
            batch=ix[start:start+8]
            pad=np.resize(batch,8)
            h=rgb[np.stack((prev[pad],pad),axis=1)]
            features[batch,:384]=np.asarray(encode(params,h))[:len(batch)]
        features[:,384:]=proprio
        mean=features[train].mean(0);std=features[train].std(0).clip(.001)
        x=torch.tensor((features-mean)/std)
        torch.manual_seed(42)
        net=head();opt=torch.optim.AdamW(net.parameters(),lr=.0005)
        generator=np.random.default_rng(42);best=float('inf')
        for epoch in range(24):
            for batch in np.array_split(generator.permutation(np.flatnonzero(train)),64):
                loss=(net(x[batch])-y[batch]).square().mean()
                opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad(): val=float((net(x[valid])-y[valid]).square().mean())
            if val<best:
                best=val
                torch.save(dict(net=net.state_dict(),mean=torch.tensor(mean),std=torch.tensor(std),epoch=epoch+1,valid_mse=val),OUT/(mode+'.pt'))
        saved=torch.load(OUT/(mode+'.pt'),weights_only=True);net.load_state_dict(saved['net']);net.eval()
        print(mode,'validation mse',best,flush=True)
        for randomize in (False,True):
            env=make_env(domain_rand=randomize,max_steps=200)
            try:
                for seed in range(852000,852012):
                    obs,info=env.reset(seed=seed);previous=obs['rgb'];touch=0;distance0=info['centroid_err'];frames=[];lat=[]
                    while True:
                        t=info['step']
                        if seed==852000 and mode=='pretrained' and (t%2==0 or info['true_success']):
                            frame=Image.fromarray(obs['rgb']).resize((256,256),Image.Resampling.NEAREST)
                            ImageDraw.Draw(frame).text((4,4),f'{t}/200  dist={info["centroid_err"]:.3f}m',fill='black')
                            frames.append(frame)
                        if info['true_success'] or t>=200:break
                        st=time.perf_counter()
                        z=np.asarray(encode(params,np.stack((previous,obs['rgb']))[None]))
                        feature=np.concatenate((z[0],obs['proprio']))
                        with torch.no_grad():action=net(torch.tensor((feature-mean)/std)).numpy()[:2]
                        assert np.isfinite(action).all()
                        lat.append((time.perf_counter()-st)*1000)
                        previous=obs['rgb']
                        obs,_,_,_,info=env.step(action)
                        touch+=int(info['in_contact'])
                    split='randomized' if randomize else 'nominal'
                    rows.append(dict(mode=mode,split=split,seed=seed,contact=int(touch>0),contact_steps=touch,entered=int(info['ever_in_zone']),success=int(info['true_success']),gain_cm=100*(distance0-info['centroid_err']),mean_ms=np.mean(lat[5:]),p99_ms=np.percentile(lat[5:],99)))
                    with (OUT/'results.csv').open('w') as f:
                        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
                    if frames:frames[0].save(OUT/(split+'.gif'),save_all=True,append_images=frames[1:],duration=100,loop=0)
            finally:env.close()
        del params
        print(mode,'evaluated',flush=True)
if __name__=='__main__':main()
