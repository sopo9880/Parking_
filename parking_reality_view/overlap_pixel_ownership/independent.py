from collections import Counter
import numpy as np
def audit(tab):
 keys='CDPHM';arms={k:Counter()for k in keys};domain=Counter();flow=Counter()
 for w in tab.values():
  t=np.array(w['hist']).reshape(5,2,2,2,2,3);assert np.all(t>=0);flow.update(w['flow'])
  for a,n in enumerate(['owner_a','owner_b','neither','both','third_conflict']):domain[n]+=int(t[a].sum())
  for idx,k in enumerate(keys,1):
   m=t.sum(axis=tuple(j for j in range(1,6)if j!=idx));ar=arms[k];ar['eligible']+=int(m[:2].sum());ar['answered']+=int(m[:2,:2].sum());ar['correct']+=int(m[0,0]+m[1,1]);ar['neither']+=int(m[2].sum());ar['neither_assigned']+=int(m[2,:2].sum())
 domain=+domain;domain['samples']=sum(domain.values())
 return dict(domain=dict(domain),arms={k:dict(v)for k,v in arms.items()},flow=dict(+flow))

