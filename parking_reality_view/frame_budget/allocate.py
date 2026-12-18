"""Frame budget in actual serialized bytes. Scores are integer millionths of source IoU."""
import numpy as np
LEVEL=(8,16,20);COST=(20,44,62)
def solver(q,cap):
    n=len(q)
    if cap<20*n:raise ValueError('minimum per object unavailable')
    rem=(cap-20*n)//6
    v=np.zeros(rem+1,dtype=np.int64);back=[]
    for row in q:
        now=v+row[0];take=np.zeros(rem+1,dtype='u1')
        for j,c in ((1,4),(2,7)):
            if c>rem:continue
            alt=v[:-c]+row[j];ok=alt>now[c:]
            now[c:]=np.maximum(now[c:],alt);take[c:][ok]=j
        v=now;back.append(take)
    out=[0]*n;i=rem
    for t in range(n-1,-1,-1):
        j=int(back[t][i]);out[t]=j;i-=(COST[j]-20)//6
    if sum(COST[j] for j in out)>cap:raise RuntimeError('budget')
    return out
def reference_value(q,cap):
    # Independent sparse exact-cost dictionary with dominance pruning.
    states={0:0}
    for r in q:
        new={}
        for c,v in states.items():
            for w,g in zip(COST,r):
                if c+w<=cap:new[c+w]=max(new.get(c+w,-1),v+g)
        best=-1;states={}
        for c,v in sorted(new.items()):
            if v>best:best=v;states[c]=v
    return max(states.values())
def priority(areas,cap,roundrobin=False):
    n=len(areas);remain=cap-n*20
    if remain<0:raise ValueError('budget')
    order=list(range(n)) if roundrobin else sorted(range(n),key=lambda i:(-areas[i],i))
    out=[0]*n
    steps=([(i,j) for j in (1,2) for i in order] if roundrobin else [(i,j) for i in order for j in (2,1)])
    for i,j in steps:
        inc=COST[j]-COST[out[i]]
        if inc>0 and inc<=remain:out[i]=j;remain-=inc
    return out
