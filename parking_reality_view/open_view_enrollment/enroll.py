import numpy as np
from collections import Counter
ARMS='FTJQV'
def predict(d,tau):
 d=np.array(d,float)
 if d.ndim!=2 or d.shape[1]!=3 or len(d)<2 or not np.isfinite(d).all():raise ValueError('two or more enrolled streams of three views needed')
 mins=d.min(1);i=int(mins.argmin());unique=sum(abs(mins-mins[i])<1e-12)==1
 out={k:(i if unique and(k=='F'or mins[i]<=tau[k])else -1)for k in 'FTJQ'}
 eligible=np.flatnonzero((d<=tau['Q']).sum(1)>=2);out['V']=int(eligible[0])if len(eligible)==1 else -1;return out
def counts(pred,true):
 r=Counter(known=0,unknown=0,right=0,wrong=0,held=0,false_accept=0,rejected=0)
 for y,k in zip(pred,true,strict=True):
    if k<0:r['unknown']+=1;r['rejected'if y<0 else'false_accept']+=1
    else:r['known']+=1;r['held'if y<0 else('right'if y==k else'wrong')]+=1
 return dict(r)
def summarize(rows):
 total={}
 for tag in ('public','field'):
    total[tag]={}
    for a in ARMS:
       q=Counter()
       for z in rows:
          if z['source']==tag:q.update(z['m'][a])
       total[tag][a]=dict(q)
 p=total['public']['V'];f=total['field']['V'];o=total['public']['Q'];t=total['public']['T']
 flags=[p['false_accept']==0,p['right']>=.8*p['known'],p['wrong']==f['wrong']==0,f['false_accept']==0 and f['right']>=.85*f['known'],p['false_accept']<o['false_accept']and p['right']>=.9*o['right'],p['right']>=t['right']and p['false_accept']<=t['false_accept']]
 return dict(totals=total,criteria=flags)

