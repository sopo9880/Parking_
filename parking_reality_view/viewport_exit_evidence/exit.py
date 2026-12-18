import numpy as np
ARMS='NBPG'
CONDITIONS={'base':(False,False),'edge':(True,False),'noise':(False,True),'both':(True,True)}
def inside(x):return np.isfinite(x).all(axis=-1)&(x>=0).all(axis=-1)&(x<=1).all(axis=-1)
def conditions(x,seed,key):
 edge,high=CONDITIONS[key];rng=np.random.default_rng(seed);valid=inside(x);d=np.minimum(x,1-x).min(axis=2);start=rng.random(valid.shape)<np.where(edge&(d<=.035),.02,.001);start&=valid;drop=start.copy()
 for h in (1,2,3):drop[h:]|=start[:-h]
 obs=x+rng.normal(0.,.003 if high else .0015,x.shape);obs[~valid|drop]=np.nan;return obs
def rules(h):
 h=np.asarray(h,float)
 if h.shape!=(4,2)or not np.isfinite(h).all():raise ValueError('complete four-point history required')
 x=np.arange(4)-1.5;c=h.mean(0);s=(x[:,None]*(h-c)).sum(0)/5;fitted=c+x[:,None]*s;err=np.max(np.abs(h-fitted),axis=0);pred=h[-1]+2*s
 def left(m):return bool(np.any(((s<0)&(pred< -m))|((s>0)&(pred>1+m))))
 return dict(N=True,B=bool(np.min(np.minimum(h[-1],1-h[-1]))<=.025),P=left(0),G=left(2*err))
def proposals(x):
 vis=np.isfinite(x).all(2);nt=len(x);ok=vis[3:nt-2].copy()
 for lag in (1,2,3):ok&=vis[3-lag:nt-2-lag]
 ok&=~vis[4:nt-1]&~vis[5:nt];out=[]
 for n,j in zip(*np.where(ok)):
    t=int(n+3);r=rules(x[t-3:t+1,j]);out.append((t,int(j),''.join(a for a in ARMS if r[a])))
 return out
def gold(x):
 ins=inside(x);known=np.isfinite(x).all(2);y=ins[:-2]&~ins[1:-1]&~ins[2:]&known[1:-1]&known[2:];return {(int(t),int(j))for t,j in zip(*np.where(y))}
def label(x,t,j):
 tri=x[t:t+3,j]
 if not np.isfinite(tri).all():return '?'
 known=[all(0<=v<=1 for v in p)for p in tri]
 if known==[True,False,False]:return '+'
 if known==[True,True,True]:return '-'
 return '?'
def calc(d):
 from collections import Counter
 sums={};day={}
 for k in CONDITIONS:
    sums[k]={};day[k]={}
    for a in ARMS:
       c=Counter();ds={}
       for q in d['clips']:
          z=q['conditions'][k][a];c.update(z);ds.setdefault(q['period'],Counter()).update(z)
       def fmt(v):
          den=v['tp']+v['fp']+v['unknown'];return {**v,'precision_lower':v['tp']/max(1,den),'recall':v['tp']/max(1,v['gold']),'precision_known':v['tp']/max(1,v['tp']+v['fp'])}
       sums[k][a]=fmt(c);day[k][a]={p:fmt(v)for p,v in ds.items()}
 g=sums['both']['G'];b=sums['both']['B'];p=sums['both']['P'];x=sums['base']['G'];flags=[x['precision_lower']>=.9,g['precision_lower']>=.8,min(x['recall'],g['recall'])>=.65,g['fp']<=.5*b['fp']and g['tp']>=.85*b['tp'],g['fp']<=.75*p['fp']and g['tp']>=.9*p['tp'],min(v['precision_lower']for v in day['both']['G'].values())>=.75]
 return dict(total=sums,by_period=day,criteria=flags)

