"""Render three observed failures of the RGB v2 baseline at control frequency."""
import csv
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from evaluate import Monitor, coords, waypoint
from shifts import StressEnv
from submission.keypoints import LandmarkPolicy


class OverlayControl(Monitor):
    def act(self, info):
        cmd = super().act(info)
        goal = waypoint(info,self.base.staged)
        u,v,f,s = coords(info)
        if goal is None:
            if self.base.staged:
                aligned = abs(s)<.034 and info['yaw_err']<.45
                offset = .13
            else:
                aligned = abs(s)<.035 and info['yaw_err']<.4 and f>-.025
                offset = .15
            goal = info['target_pos'] if aligned else info['target_pos']+offset*u
        self.goal = None if info['in_dock_zone'] else goal
        return cmd


def render(seed):
    env = StressEnv('id')
    obs,i = env.reset(seed=seed)
    policy = LandmarkPolicy('runs/v2/landmarks-24.pt',12)
    ctrl = OverlayControl(False)
    policy.control = ctrl
    out=Path('runs/v2/replays')
    out.mkdir(exist_ok=True)
    records,frames=[],[]
    def project(p):
        view=(np.array([*p,.025])-env.data.cam_xpos[0])@env.data.cam_xmat[0].reshape(3,3)
        xy=63.5+64/np.tan(np.deg2rad(env.model.cam_fovy[0]/2))*view[:2]*[1,-1]/(-view[2])
        return tuple(np.rint((xy+.5)*3-.5).astype(int))
    previous=0
    last_switch=-100
    while True:
        t=i['step']
        done=i['true_success'] or t>=200
        if not done:
            cmd=policy.act(obs['rgb'],obs['proprio'])
        if ctrl.switches!=previous:
            last_switch=t
            previous=ctrl.switches
        wall=any((c.geom1 in env._block_geom_ids and c.geom2 in env._dock_wall_geom_ids) or
                 (c.geom2 in env._block_geom_ids and c.geom1 in env._dock_wall_geom_ids) for c in env.data.contact)
        u,v,f,s=coords(i)
        records.append([t,f,s,i['centroid_err'],np.degrees(i['yaw_err']),int(wall),
                        int(i.get('in_contact',False)),ctrl.switches,int(i['in_dock_zone']),int(i['true_success'])])
        canvas=Image.new('RGB',(384,478),'#141921')
        canvas.paste(Image.fromarray(obs['rgb']).resize((384,384),Image.Resampling.NEAREST))
        draw=ImageDraw.Draw(canvas)
        target=i['target_pos']
        tip=target+.105*u
        color='#59ffeb'
        draw.line([project(target+.045*u),project(tip)],fill=color,width=3)
        for side in (-1,1):
            draw.line([project(tip),project(tip-.018*u+side*.012*v)],fill=color,width=3)
        if ctrl.goal is not None and not done:
            x,y=project(ctrl.goal)
            draw.ellipse((x-6,y-6,x+6,y+6),outline='#ff4ccd',width=3)
        lines=[f'Seed {seed}    Step {t:03d}/200    '+('TIMEOUT' if done else ('SWITCH' if t-last_switch<8 else '')),
               'Cyan arrow: dock opening   Pink ring: push goal',
               f'Rule: {"staging" if ctrl.base.staged else "direct"}    Switches: {ctrl.switches}    Wall contact: {"yes" if wall else "no"}',
               f'Goal distance: {i["centroid_err"]*100:.1f} cm    Angle error: {np.degrees(i["yaw_err"]):.0f} deg']
        for k,line in enumerate(lines):
            draw.text((8,388+k*21),line,font=ImageFont.load_default(size=14),fill='white')
        frames.append(canvas)
        if done: break
        obs,_,_,_,i=env.step(cmd)
    env.close()
    assert len(records)==201 and not i['true_success']
    frames[0].save(out/f'{seed}.gif',save_all=True,append_images=frames[1:],duration=50,loop=0,disposal=2)
    with (out/f'{seed}.csv').open('w') as stream:
        writer=csv.writer(stream)
        writer.writerow(['step','front_m','side_m','distance_m','yaw_deg','wall','pin','switches','zone','success'])
        writer.writerows(records)


if __name__=='__main__':
    for seed in [920417,922800,921202]:
        render(seed)
