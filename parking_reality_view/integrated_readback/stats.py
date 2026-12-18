"""Privacy-preserving distribution summaries; ordinary linear sample quantiles."""
from pathlib import Path
from math import isclose
OUT=Path(__file__).resolve().parents[1]/'reports/integrated-readback'
def q(v,p):
    if not v or not 0<=p<=1:raise ValueError('quantile domain')
    s=sorted(v);z=p*(len(s)-1);i=int(z);return s[i]+(z-i)*(s[min(i+1,len(s)-1)]-s[i])
def gain(a,b):
    if a<=0:raise ValueError('zero denominator')
    return (1-b/a)*100
def summary(d):
    x=d['distribution'];part={g:{k:{n:q(z,p) for n,z,p in [('p50_ms',v['ms'],.5),('p95_ms',v['ms'],.95),('p50_cpu',v['cpu'],.5),('p95_mib',v['mib'],.95)]} for k,v in a.items()} for g,a in x.items()}
    together={k:q(x['cdn'][k]['ms']+x['cud'][k]['ms'],.5) for k in 'SRG'};delta=gain(together['S'],together['G'])
    ok=[d['ref_equal']==d['unique']==120,d['equal_output']==d['total_output']==2700,delta>=20,all(v['G']['p95_ms']<=v['S']['p95_ms'] for v in part.values()),all(v['G']['p95_mib']<=.9*v['S']['p95_mib'] for v in part.values()),all(v['G']['p95_ms']<250 for v in part.values())]
    return dict(by_bundle=part,all_medians=together,gain_S_G=delta,criteria=ok,n_pass=sum(ok))
