"""Anonymous wall-clock calibration. Coordinates only used to filter transverse distance."""
from statistics import median
import numpy as np
def stamp(xs,ys,shift):
    return [(t+(shift if s==1 else 0),s,y,v) for t,s,y,v in xs],[(t+(shift if s==1 else 0),s,y) for t,s,y in ys]
def subset(xs,ys,gt,ok):
    xi=[i for i,v in enumerate(xs) if ok(v[0])];yi=[j for j,v in enumerate(ys) if ok(v[0])];xref={v:k for k,v in enumerate(xi)};ysub=[ys[j] for j in yi]
    return [xs[i] for i in xi],ysub,{k:xref[gt[j]] for k,j in enumerate(yi) if j in gt and gt[j] in xref}
def pairs(xs,ys):
    edges={(i,j) for i,(t,s,y,_) in enumerate(xs) for j,(u,d,z) in enumerate(ys) if s==-d and -30<=u-t<=130 and abs(z-y)<=6}
    from collections import Counter
    a=Counter(i for i,j in edges);b=Counter(j for i,j in edges)
    common=sorted((i,j) for i,j in edges if a[i]==b[j]==1)
    # A second join checks both source and destination uniqueness separately.
    unique={i:next(iter(js)) for i in range(len(xs)) if len(js:={j for u,j in edges if u==i})==1}
    back={j:next(iter(ii)) for j in range(len(ys)) if len(ii:={i for i,v in edges if v==j})==1}
    assert set(common)=={(i,j) for i,j in unique.items() if back.get(j)==i}
    return common
def fit(xs,ys,w):
    p=pairs(xs,ys);a={-1:[],1:[]};res=[]
    for i,j in p:
        t,s,y,v=xs[i];u,d,z=ys[j];elapsed=(u-t)/5;a[d].append(elapsed);vx=v[0] if v is not None else 2.;res.append(d*(elapsed-w/max(.5,vx)))
    ok=min(map(len,a.values()))>=3
    # Return ticks, None means no evidence rather than exact zero.
    norm=lambda h:max(-30,min(30,int(round(h*5))))
    h={'Z':0,'A':norm(median(a[1])-w/2) if len(a[1])>=3 else None,'B':norm((median(a[1])-median(a[-1]))/2) if ok else None,'V':norm(median(res)) if ok else None}
    return h,p

