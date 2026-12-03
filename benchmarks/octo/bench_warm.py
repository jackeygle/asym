import os,json,time
from pathlib import Path
import numpy as np
from PIL import Image
import jax
import jax.numpy as jnp
from flax.serialization import msgpack_restore
jax.random.KeyArray=jax.Array
jax.tree_map=jax.tree_util.tree_map
from octo.model.octo_module import OctoModule
cfg=json.loads(Path('weights/config.json').read_text())['model']
cfg['task_tokenizers']={} # use the native image-goal modality
m=OctoModule.create(**cfg)
p=jax.device_put(msgpack_restore(Path('weights/checkpoint').read_bytes()))
examples=np.load('../../data/demos.npz')
frames=examples['rgb'][:205]
goal=jax.device_put(np.asarray(Image.fromarray(frames[0]).resize((256,256)))[None])
@jax.jit
def infer(p,x,g,key):
    net=m.bind({'params':p})
    mask=jnp.ones(x.shape[:2],bool)
    tokens=net.octo_transformer({'image_primary':x,'timestep_pad_mask':mask,'pad_mask_dict':{'image_primary':mask}},{'image_primary':g},mask,train=False)
    return net.heads['action'].predict_action(tokens,train=False,rng=key)
platform=jax.devices()[0].platform
assert platform==os.environ['EXPECTED'],jax.devices()
print(jax.devices(),flush=True)
rng=np.random.default_rng(42);times=[]
x0=np.zeros((1,2,256,256,3),np.uint8)
jax.block_until_ready(infer(p,x0,goal,np.array([0,1],np.uint32)))
for i in range(205):
    t=time.perf_counter()
    x=np.stack([np.asarray(Image.fromarray(frames[j]).resize((256,256),Image.Resampling.BILINEAR)) for j in (max(i-1,0),i)])[None]
    a=np.asarray(infer(p,x,goal,rng.integers(0,2**32,2,dtype=np.uint32)))
    times.append(1000*(time.perf_counter()-t))
    if i==0:print('first',times[0],a.shape,flush=True)
    assert a.shape==(1,4,7) and np.isfinite(a).all()
stats=dict(device=jax.devices()[0].device_kind,first_ms=times[0],mean_ms=np.mean(times[5:]),p99_ms=np.percentile(times[5:],99),samples_ms=times[5:])
Path(platform+'_prewarmed.json').write_text(json.dumps(stats))
print({k:v for k,v in stats.items() if k!='samples_ms'},flush=True)
