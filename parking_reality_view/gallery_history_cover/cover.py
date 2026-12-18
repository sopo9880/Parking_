import itertools
from collections import Counter
import numpy as np
ARMS=('I','U','K','A')
def distances(x,y):return np.clip(1-np.asarray(x)@np.asarray(y).T,0,2)
def selection(x):
 if len(x)!=12:raise ValueError('twelve history images required')
 d=distances(x,x);np.fill_diagonal(d,0)
 chosen=min(itertools.combinations(range(12),3),key=lambda ids:(float(d[:,ids].min(axis=1).max()),float(d[:,ids].min(axis=1).mean()),ids))
 # Scalar, loop-based audit of all candidate radii; ties also minimize mean.
 li=[]
 for c in itertools.combinations(range(12),3):
    vals=[min(d[i,j]for j in c)for i in range(12)];li.append((float(max(vals)),float(np.mean(vals)),c))
 if abs(min(li)[0]-max(min(d[i,j]for j in chosen)for i in range(12)))>1e-12:raise ValueError('not minimax')
 return {'I':(0,1,2),'U':(0,5,11),'K':chosen,'A':tuple(range(12))}
def classify(known,v,t):
 d=np.array([distances([v],x).min()for x in known]);j=int(np.argmin(d));return j if d[j]<=t and int((abs(d[j]-d)<1e-12).sum())==1 else -1
def counts(a,tr):
 q=Counter(known=0,unknown=0,correct=0,held=0,wrong=0,bad=0,reject=0)
 for x,z in zip(a,tr,strict=True):
    if z<0:q['unknown']+=1;q['bad'if x>=0 else'reject']+=1
    else:q['known']+=1;q['held'if x<0 else('correct'if x==z else'wrong')]+=1
 return dict(q)
def summary(rows):
 groups={}
 for s in ('field','public'):
    groups[s]={}
    for a in ARMS:
       c=Counter()
       for r in rows:
          if r['s']==s:c.update(r['m'][a])
       groups[s][a]=dict(c)
 p=groups['public'];f=groups['field'];k=p['K'];h=f['K']
 flags=[k['correct']>=p['I']['correct']+.10*k['known'],k['correct']>=p['U']['correct']+.05*k['known'],k['wrong']==k['bad']==0,h['correct']>=.9*h['known'] and h['wrong']==h['bad']==0,k['correct']>=.9*p['A']['correct'],all(x['m']['K']['correct']>=x['m']['I']['correct']for x in rows if x['s']=='public')]
 return dict(totals=groups,criteria=flags)

