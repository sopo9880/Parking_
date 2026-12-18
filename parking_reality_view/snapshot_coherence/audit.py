"""Independent exhaustive tuple oracle; never calls streaming chooser."""
from itertools import product
from bisect import bisect_right
from data import *
def evaluate(views,m):
    if not all(views):return None
    if m=='A':return tuple(v[-1] for v in views)
    ds=[dict(v) for v in views]
    if m=='N':return tuple((max(d),d[max(d)]) for d in ds)
    # Only neighboring times can be in any feasible exact/one-tick tuple.
    choices=[]
    for a in ds[0]:
        for b in range(a-1,a+2):
            if b not in ds[1]:continue
            for c in range(max(a,b)-1,min(a,b)+2):
                if c not in ds[2]:continue
                z=(a,b,c);span=max(z)-min(z)
                if span<=int(m=='B'):choices.append(((min(z),-span,sum(z),z),z))
    if not choices:return None
    z=max(choices)[1];return tuple((t,d[t]) for t,d in zip(z,ds))
def verify(sn,r,arr):
    events,_=traffic(sn,r)
    ev=sorted(enumerate(events),key=lambda row:(row[1][0],row[0]))
    ts=[x[1][0] for x in ev]
    counts=[0]*4
    for t in range(10,N):
        # Synthetic delay <=12, rearward clock step only. Keeping 30 is conservative.
        window=ev[bisect_right(ts,t-30):bisect_right(ts,t)]
        view=[[(e[2],e[3]) for _,e in window if e[1]==c and t-8<=e[2]<=t] for c in range(3)]
        for j,m in enumerate("ANEB"):
            z=evaluate(view,m);result=arr[t-10,j].tolist()
            assert (z is None and result==[[-1,-1]]*3) or (z is not None and tuple(map(tuple,result))==z)
            counts[j]+=1
    return sum(counts)
