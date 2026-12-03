"""Summarize paired binary outcomes on preselected layouts."""
from pathlib import Path
import csv
import json
from math import comb
from statistics import median

out=Path('runs/v2')
data=[r for p in sorted(out.glob('paired-*.csv')) for r in csv.DictReader(p.open())]
assert len(data)==512
summary={}
for group in ('behind','front'):
    rows=[r for r in data if r['group']==group]
    a={(r['split'],r['seed']):r for r in rows if r['variant']=='A'}
    b={(r['split'],r['seed']):r for r in rows if r['variant']=='B'}
    assert a.keys()==b.keys() and len(a)==64
    report={}
    for metric in ('crossed','mouth','success'):
        wins=sum(int(a[k][metric])<int(b[k][metric]) for k in a)
        losses=sum(int(a[k][metric])>int(b[k][metric]) for k in a)
        n=wins+losses
        report[metric]=dict(A=sum(int(r[metric]) for r in a.values()),
                            B=sum(int(r[metric]) for r in b.values()),gained=wins,lost=losses,
                            mcnemar_exact_p=min(1.,2*sum(comb(n,k) for k in range(min(wins,losses)+1))/2**n))
    flagged={k for k in a if int(a[k]['progress_switches'])>0}
    report['A_switched_during_progress']=len(flagged)
    report['B_rescued_among_flagged']=sum(a[k]['success']=='0' and b[k]['success']=='1' for k in flagged)
    report['flagged_A_failures']=sum(a[k]['success']=='0' for k in flagged)
    report['ever_detour']={v:sum(int(r['detour_steps'])>0 for r in arm.values()) for v,arm in [('A',a),('B',b)]}
    summary[group]=report
summary['legacy_confirmation']={s:sum(int(r['success']) for r in data if r['group']=='confirmation' and r['split']==s) for s in ('id','physics','visual','combined')}
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))

