"""Summarize terminal stalls using the final 30 control intervals."""
import csv
from collections import Counter,defaultdict
from math import degrees,hypot
from pathlib import Path
from statistics import median

root=Path("runs/v2/b_diagnostics")
rows=list(csv.DictReader(open("runs/v2/replays/results.csv")))
all_metrics=[]
for r in rows:
    traces=root/'traces'/f"{r['split']}-{r['seed']}-rgb_B.csv"
    if not traces.exists():continue
    tr=[{k:float(v) for k,v in x.items()} for x in csv.DictReader(traces.open())]
    assert int(tr[-1]['success'])==int(r['success'])
    assert int(tr[-1]['switches'])==int(r['switches'])
    if r['success']=='1':continue
    tail=tr[-31:]
    travel=sum(hypot(a['block_x']-b['block_x'],a['block_y']-b['block_y']) for a,b in zip(tail,tail[1:]))
    t=tail[1:]
    def count(k):return int(sum(s[k] for s in t))
    mouth=[s for s in tr if .055 <= s['front'] <= .23 and abs(s['side'])<=.055]
    assert bool(mouth)==bool(int(r['mouth']))
    level='mouth' if mouth else ('crossed' if int(r['crossed']) else 'behind')
    nearest=min(tr,key=lambda s:s['distance'])
    stopped=travel<.01
    if not stopped:kind='moving'
    elif count('wall')>=20 and count('pin_block')>=20:kind='wall_and_pin'
    elif count('pin_block')==0:kind='no_contact'
    else:kind='other_stall'
    all_metrics.append(dict(seed=r['seed'],level=level,stall=stopped,kind=kind,travel_cm=100*travel,
        pin=count('pin_block'),wall=count('wall'),pinwall=count('pin_wall'),switches=int(tr[-1]['switches']),
        boundary=sum(max(abs(s['pin_x']),abs(s['pin_y']))>.29 for s in t),
        pin_travel_cm=100*sum(hypot(a['pin_x']-b['pin_x'],a['pin_y']-b['pin_y']) for a,b in zip(tail,tail[1:])),
        pushing=count('pushing'),entered=any(s['zone'] for s in tr),near_cm=nearest['distance']*100,
        near_yaw=degrees(nearest['yaw']),first_mouth_yaw=degrees(mouth[0]['yaw']) if mouth else None,
        first_mouth_step=mouth[0]['step'] if mouth else None,
        close_wrong=any(s['distance']<=.025 for s in tr) and not any(s['zone'] for s in tr),
        near_pose_error_cm=median(s['pos_error'] for s in tr)*100,
        false_stop=sum(s['estimated_zone'] and not s['zone'] for s in tr[:-1])))
if len(all_metrics)==58:
    with (root/'failure_summary.csv').open('w') as f:
        w=csv.DictWriter(f,all_metrics[0]);w.writeheader();w.writerows(all_metrics)
for name in ['behind','crossed','mouth','all']:
    g=[x for x in all_metrics if x['level']==name or name=='all']
    if not g:continue
    print(name,len(g), Counter(x['kind'] for x in g), 'zone',sum(x['entered'] for x in g),'near pos only',sum(x['close_wrong'] for x in g),'no contact tail',sum(x['pin']==0 for x in g),'both walls pin>=20',sum(x['wall']>=20 and x['pin']>=20 for x in g),'switch median',median(x['switches'] for x in g),'closest cm',median(x['near_cm'] for x in g),'false stop episodes',sum(x['false_stop']>0 for x in g))
    if name=='mouth':print('mouth first yaw',median(x['first_mouth_yaw'] for x in g),'step',median(x['first_mouth_step'] for x in g),'yaw>30',sum(x['first_mouth_yaw']>30 for x in g))
    for k in ['wall_and_pin','no_contact','moving']:
        print(k,[x['seed'] for x in g if x['kind']==k][:4])
