from pathlib import Path
from collections import Counter
OUT=Path(__file__).resolve().parents[1]/'reports/stale-grid-hold'
def summarize(d):
    sums={stage:{m:Counter() for m in 'KZUDF'} for stage in ('interrupted','normal','recovery')}
    for rows in d['cameras'].values():
        for stage,hm in rows.items():
            for m,a in hm.items():sums[stage][m].update(a)
    def val(k,metric):return sums['interrupted'][k][metric]
    n=val('F','preventable');rate=lambda k: val(k,'prevented')/n if n else 0
    cams=sum(rows['interrupted']['F']['prevented']>rows['interrupted']['U']['prevented'] for rows in d['cameras'].values())
    a=sums['normal']['F'];lost=a['unknown']/a['cells'];ok=[n>=50,rate('F')>=.4,rate('F')-rate('U')>=.1,rate('F')-rate('D')>=.05,cams>=4,lost<=.01]
    return dict(sums=sums,prevention={k:rate(k) for k in 'KZUDF'},better_cams=cams,normal_unknown=lost,criteria=ok,n_pass=sum(ok))
