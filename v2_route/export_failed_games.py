"""Export and verify one GIF per failed B rollout on the 64 preselected behind-dock layouts."""
import csv
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from evaluate import Monitor, coords, choose
from shifts import StressEnv
from submission.keypoints import LandmarkPolicy

ROOT=Path("runs/v2")
OUT=ROOT/"replays"

def frame(rgb,env,info,step):
    im=Image.new('RGB',(128,144),(26,32,40))
    im.paste(Image.fromarray(rgb))
    draw=ImageDraw.Draw(im)
    u=coords(info)[0]
    v=np.array([-u[1],u[0]])
    def pixel(xy):
        cam=(np.array([*xy,.025])-env.data.cam_xpos[0])@env.data.cam_xmat[0].reshape(3,3)
        return tuple(63.5+64/np.tan(np.deg2rad(env.model.cam_fovy[0]/2))*cam[:2]*[1,-1]/(-cam[2]))
    pos=info['target_pos']
    tip=pos+.112*u
    draw.line([pixel(pos+.055*u),pixel(tip)],fill='#4fffe5')
    for sign in (-1,1):
        draw.line([pixel(tip),pixel(tip-.019*u+sign*.012*v)],fill='#4fffe5')
    draw.text((3,129),f'Step {step:03d}/200',fill='white')
    return im


def replay(split,seed,policy,env,previous):
    obs,info=env.reset(seed=seed)
    policy.reset()
    control=Monitor(True)
    policy.control=control
    frames=[frame(obs['rgb'],env,info,0)]
    mouth=crossed=False
    while True:
        action=policy.act(obs['rgb'],obs['proprio'])
        obs,_,done,truncated,info=env.step(action)
        frames.append(frame(obs['rgb'],env,info,info['step']))
        _,_,f,s=coords(info)
        mouth |= .055<=f<=.23 and abs(s)<=.055
        crossed |= f>=.045
        if done or truncated:break
    check=[int(crossed),int(mouth),int(info['true_success']),control.switches]
    if previous is not None:
        expected=[int(previous[k]) for k in ('crossed','mouth','success','switches')]
        if check!=expected:
            print(f'Replay discrepancy {split} {seed}: {expected} -> {check}',flush=True)
    name = f'{split}-{seed}.gif'
    row = dict(split=split,seed=seed,crossed=int(crossed),mouth=int(mouth),
               success=int(info['true_success']),switches=control.switches,steps=info['step'],
               replay_matches='' if previous is None else int(expected==check),
               gif='' if info['true_success'] else name)
    if info['true_success']:
        return row
    assert len(frames)==201
    target=OUT/name
    tmp=target.with_suffix('.tmp')
    palette=frames[0].quantize(colors=256)
    indexed=[im.quantize(palette=palette,dither=Image.Dither.NONE) for im in frames]
    indexed[0].save(tmp,format='GIF',save_all=True,append_images=indexed[1:],duration=50,loop=0,optimize=False)
    tmp.replace(target)


    return row


def gallery(rows):
    failed=[r for r in rows if not r['success']]
    parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>槽后失败回放</title>',
           '<style>body{font:16px system-ui;max-width:980px;margin:2em auto;background:#f6f7fa;color:#192637}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:10px}figure{background:white;margin:0;padding:10px}img{width:100%;image-rendering:pixelated}</style>',
           f'<h1>改版 B · 槽后失败回放</h1><p>已测试 {len(rows)}/64 局，失败 {len(failed)} 局。青色箭头朝向槽口。点击画面可单独打开。</p><main>']
    for r in failed:
        status='到过槽前区域' if r['mouth'] else ('到了开口侧，没到槽前区域' if r['crossed'] else '没绕到开口侧')
        split='常规布局' if r['split']=='id' else '物理扰动'
        parts.append(f'<figure><figcaption>{r["seed"]} · {split} · {status}</figcaption><a href="{r["gif"]}"><img loading="lazy" src="{r["gif"]}"></a></figure>')
    tmp=OUT/'index.tmp'
    tmp.write_text('\n'.join(parts+['</main></html>']))
    tmp.replace(OUT/'index.html')


def main():
    old={(r['split'],int(r['seed'])):r for p in ROOT.glob('paired-*.csv') for r in csv.DictReader(p.open()) if r['group']=='behind' and r['variant']=='B'}
    rows=[]
    gallery(rows)
    policy=LandmarkPolicy(ROOT/'landmarks-24.pt',12)
    with (OUT/'results.csv').open('w') as stream:
        writer=None
        for split in ['id','physics']:
            env=StressEnv(split)
            try:
                for n in range(32):
                    band=920000+100*(n+32*int(split=='physics'))
                    seed=choose(env,band,True)
                    row=replay(split,seed,policy,env,old.get((split,seed)))
                    if writer is None:
                        writer=csv.DictWriter(stream,row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
                    rows.append(row)
                    gallery(rows)
            finally:
                env.close()
    expected={r['gif'] for r in rows if not r['success']}
    assert len(rows)==len({r['seed'] for r in rows})==64
    assert expected=={p.name for p in OUT.glob('*.gif')}
    for name in expected:
        with Image.open(OUT/name) as image:
            assert image.n_frames==201,name
    print('Verified',len(expected),'full failed rollouts out of',len(rows),flush=True)


if __name__=='__main__':
    main()
