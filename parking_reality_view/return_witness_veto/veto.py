import numpy as np
MODES=('short','long','var')
ARMS=('G','A','F','H')
def observed(x,seed,mode):
 from exit import inside
 if mode not in MODES:raise ValueError('mode')
 rng=np.random.default_rng(seed);ins=inside(x);d=np.minimum(x,1-x).min(axis=2);starts=(rng.random(ins.shape)<np.where(d<=.035,.02,.001))&ins;obs=x+rng.normal(0,.003,x.shape);span={'short':4,'long':8,'var':0}[mode]
 if not span:sizes=np.random.default_rng(seed+500).choice([2,4,8,12],size=ins.shape)
 drop=starts.copy()
 for k in range(1,span or 12):
    mask=starts[:-k] if span else starts[:-k]&(sizes[:-k]>k);drop[k:]|=mask
 obs[~ins|drop]=np.nan
 return obs
def points(raw):
 raw=np.asarray(raw,float);ix=np.flatnonzero(np.isfinite(raw).all(axis=1));v=raw[ix];z=np.lexsort((v[:,1],v[:,0])) if len(v) else np.array([],int);return v[z],ix[z]
def born(before,now):
 if not len(now)or not len(before):return np.ones(len(now),bool)
 return np.min(((now[:,None]-before[None,:])**2).sum(axis=2),axis=1)>.03**2
def nearest(anchor,items):
 # Candidates are coordinates only; the return index is for post-hoc attribution.
 if not len(items):return None
 ds=((items-anchor)**2).sum(1);i=int(np.argmin(ds));return i if ds[i]<=.018**2 and np.count_nonzero(np.abs(ds-ds[i])<1e-12)==1 else None
def witnesses(obs,t,j):
 ref=obs[t,j];ret={};end=t+6
 if end>=len(obs):return None
 for u in range(t+3,end+1):
    v,indices=points(obs[u]);pv,_=points(obs[u-1]);mask=born(pv,v)
    for letter,z in [('A',np.arange(len(v))),('F',np.flatnonzero(mask))]:
       b=nearest(ref,v[z])
       if letter not in ret and b is not None:ret[letter]=(u,int(indices[z[b]]))
    # Noncausal negative control uses the past only; it cannot observe the actual return.
 for u in range(max(0,t-6),max(0,t-2)):
    v,idx=points(obs[u]);b=nearest(ref,v)
    if b is not None:ret['H']=(u,int(idx[b]));break
 return ret
def totals(d):
 from collections import Counter
 out={};period={}
 for k in MODES:
    out[k]={};period[k]={}
    for a in ARMS:
       c=Counter();by={}
       for z in d['clips']:
          v=z['m'][k][a];c.update(v);by.setdefault(z['period'],Counter()).update(v)
       def describe(z):return {**z,'precision_lower':z['tp']/max(1,z['tp']+z['fp']+z['unknown']),'recall':z['tp']/max(1,z['gold'])}
       out[k][a]=describe(c);period[k][a]={k:describe(v)for k,v in by.items()}
 b=out['short']['G'];f=out['short']['F'];v=out['var']['F'];g=out['var']['G'];a=out['var']['A'];flags=[f['fp']<=.5*b['fp']and f['tp']>=.95*b['tp'],v['fp']<=.65*g['fp']and v['tp']>=.90*g['tp'],v['precision_lower']>=.75,all(z['fp']<=.75*period['var']['G'][day]['fp'] for day,z in period['var']['F'].items()),out['long']['F']['fp']<=.8*out['long']['G']['fp'],v['tp']>=a['tp'] and v['removed_other']<=a['removed_other']]
 return dict(total=out,by_period=period,criteria=flags)

