from collections import Counter
import numpy as np
A='BHE'
def pool(ls):
 z=Counter()
 for r in ls:z.update(r)
 k=dict(z)
 for a in A:
    for nm in ('hit','alt'):
        k[a+nm+'rate']=z[a+nm]/max(z['match'],1)
    k[a+'coverage']=z[a+'hit']/max(z['gt'],1)
 return k
def diff(z,a='E',b='B',suffix='hitrate'):return z[a+suffix]-z[b+suffix]
def calc(d):
 ds=sorted(d['photos']);groups={}
 for s in ds+['all']:
    ss=ds if s=='all' else [s];sets=[v for k in ss for v in d['photos'][k]];g={m:pool([v[m] for v in sets]) for m in ('all','near','small')}
    for a in A:
        x=[v/1e6 for k in ss for v in d['errors'][k][a]];g['all'][a+'median']=float(np.quantile(x,.5));g['all'][a+'p90']=float(np.quantile(x,.9))
    groups[s]=g
 rng=np.random.default_rng(7730);agg=np.zeros((2000,2),np.int64)
 for s in ds:
    q=np.array([[r['all']['Ehit']-r['all']['Bhit'],r['all']['match']] for r in d['photos'][s]],np.int64);idx=rng.integers(0,len(q),(2000,len(q)));agg+=q[idx].sum(1)
 ci=np.quantile(agg[:,0]/agg[:,1],[.025,.975]).tolist()
 t=[groups[k]['all'] for k in ds];near=groups['all']['near'];bars=[all(len(d['photos'][k])==64 for k in ds) and len(ds)==2 and d['sealed']==512 and d['crosschecked']==2*groups['all']['all']['match'],all(diff(q)>=.05 for q in t),ci[0]>.02,all(diff(q,suffix='coverage')>=.01 for q in t),diff(near)>=.05 and all(q['Ep90']<=.95*q['Bp90'] and q['Emissing']<=.01*q['match'] for q in t),all(diff(q,suffix='altrate')>=0 and diff(q,'E','H')>=-.01 for q in t)]
 return dict(groups=groups,ci=ci,criteria=bars)

