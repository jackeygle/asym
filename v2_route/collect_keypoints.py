"""Generate contact and pre-contact scenes with projected landmarks as training labels."""
import sys
import mujoco
import numpy as np
from shifts import StressEnv
from probe_teacher import PushTeacher
from asym_dock.scene import yaw_to_quat
from submission.controller import unit

def landmarks(env, info):
    points=[]
    for obj,z in [('block',.03),('target',.025)]:
        pos=info[obj+'_pos'];ang=info[obj+'_yaw']
        axis=np.array([np.cos(ang),np.sin(ang)])
        for p in (pos,pos+.075*axis):
            points.append([*p,z])
    for x,y in [(-.28,-.28),(.28,-.28),(.28,.28),(-.28,.28)]:
        points.append([x,y,.03])
    view=(np.asarray(points)-env.data.cam_xpos[0])@env.data.cam_xmat[0].reshape(3,3)
    focal=64/np.tan(np.deg2rad(env.model.cam_fovy[0]/2))
    return (63.5+focal*view[:,:2]*[1,-1]/(-view[:,2:])).astype('float32')

def main(shard):
    images=[];labels=[]
    rng=np.random.default_rng(42+shard)
    for split in ('id','visual','physics','combined'):
        env=StressEnv(split); render=env.render;env.render=lambda:None
        for n in range(90):
            _,info=env.reset(seed=40000+shard*1000+n)
            if n%3:
                yaw=info['target_yaw'];mouth=np.array([np.cos(yaw),np.sin(yaw)])
                side=np.array([-mouth[1],mouth[0]])
                pos=info['target_pos']+mouth*rng.uniform(-.005,.19)+side*rng.uniform(-.07,.07)
                a=env._target_qpos_adr
                env.data.qpos[a:a+2]=np.clip(pos,-.235,.235)
                env.data.qpos[a+3:a+7]=yaw_to_quat(yaw+rng.normal(0,.52))
                mujoco.mj_forward(env.model,env.data);info=env._get_info()
            teacher=PushTeacher()
            for step in range(65):
                if step in (0,15,37,64):
                    images.append(render());labels.append(landmarks(env,info))
                _,_,term,trunc,info=env.step(teacher.act(info))
                if term or trunc: break
        env.close()
    np.savez_compressed(f'runs/v2/train-{shard}.npz',rgb=images,xy=labels)
if __name__=='__main__': main(int(sys.argv[1]))
