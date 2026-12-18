"""Causal three-stream selector; opaque packet tokens. No camera geometry/identity."""
from itertools import product
MODES="ANEB"
def eligible(history,now,limit=8):
    return [r for r in history if 0<=now-r[0]<=limit]
def choose(views,mode):
    if not all(views):return None
    if mode=="A":return tuple(v[-1] for v in views)
    maps=[{r[0]:r for r in v} for v in views]
    if mode=="N":return tuple(m[max(m)] for m in maps)
    if mode=="E":
        overlap=set(maps[0]).intersection(maps[1],maps[2])
        return tuple(m[max(overlap)] for m in maps) if overlap else None
    if mode!="B":raise ValueError(mode)
    # In a feasible tuple its minimum must appear as a stamp. Scan newest first.
    for t in sorted(set.union(*(set(m) for m in maps)),reverse=True):
        if all(t in m for m in maps):return tuple(m[t] for m in maps)
        if all(t in m or t+1 in m for m in maps):
            # Not all three have t; at least one must retain it as floor.
            # If all had t+1 we'd have returned that newer tuple already.
            return tuple(m.get(t+1,m.get(t)) for m in maps)
    return None
def replay(packets,n,begin=10):
    hist=[[] for _ in range(3)]
    queue=sorted(enumerate(packets),key=lambda z:(z[1][0],z[0]))
    at=0
    for t in range(n):
        while at<len(queue) and queue[at][1][0]<=t:
            arrival,cam,stamp,key=queue[at][1];at+=1
            hist[cam].append((stamp,key))
        for c in range(3):hist[c]=[r for r in hist[c] if r[0]>=t-8]
        if t>=begin:
            view=[eligible(v,t) for v in hist]
            yield t,{m:choose(view,m) for m in MODES}
