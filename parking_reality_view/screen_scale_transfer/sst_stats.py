import numpy as np
from collections import Counter
def channel(p,y):
 p=np.asarray(p,int);y=np.asarray(y,int);e=p-y;de=np.diff(p);dy=np.diff(y);v=dy==0
 return dict(n=len(y),ae=int(abs(e).sum()),exact=int(np.count_nonzero(e==0)),over=int((e>0).sum()),under=int((e<0).sum()),stable_pairs=int(v.sum()),false_change=int(np.count_nonzero(de[v])),false_size=int(abs(de[v]).sum()))
def independent(p,y):
 z=Counter(dict(n=0,ae=0,exact=0,over=0,under=0,stable_pairs=0,false_change=0,false_size=0));old=None
 for a,b in zip(p,y,strict=True):
    z.update(n=1,ae=abs(int(a)-int(b)),exact=int(a==b),over=int(a>b),under=int(a<b))
    if old is not None and b==old[1]:z.update(stable_pairs=1,false_change=int(a!=old[0]),false_size=abs(int(a)-int(old[0])))
    old=(a,b)
 return dict(z)
def calc(d):
 res={}
 for a,v in d['methods'].items():
    q=Counter()
    for p in v['cam']:q.update(p)
    res[a]=dict(**q,mae=q['ae']/q['n'],joint=v['joint'],pos=v['pos'])
 o,h,k,l,x=[res[a] for a in 'OHKLD'];bar=[d['tested']==94 and d['reviews']==42 and d['positives']==45 and d['cached']==498 and len(d['methods'])==5,h['ae']<=.9*o['ae'],h['joint']>=o['joint']+3,h['false_change']<=o['false_change'] and all(u['ae']<=w['ae']+3 for u,w in zip(d['methods']['H']['cam'],d['methods']['O']['cam'])),h['pos']['p20']>=o['pos']['p20']+2 and h['pos']['p12']>=o['pos']['p12'],h['ae']<=.95*x['ae'] and h['ae']<=1.05*k['ae']]
 return dict(summary=res,criteria=bar)

