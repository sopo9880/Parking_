"""Receiver only: no reference car coordinates, offsets or real capture times."""
from bisect import bisect_right
MODES='RPMG'
def probe_bounds(obs):
    # (send, echo, receive); assume only nonnegative travel and honest endpoint.
    s,c,r=obs
    if s>r:raise ValueError('negative RTT')
    return c-r,c-s
def envelope(order,probes):
    before=[(lo,hi) for seq,lo,hi in probes if seq<order]
    after=[(lo,hi) for seq,lo,hi in probes if seq>order]
    if not before or not after:return None
    # Intersection of every before/after pair's convex hull.
    low=min(max(a for a,_ in before),max(a for a,_ in after))
    high=max(min(b for _,b in before),min(b for _,b in after))
    return (low,high) if low<=high else None
def select(views,now):
    cand=[[v for v in vs if now-80<=v[0]<=v[1]<=now] for vs in views]
    for floor in sorted({r[0] for c in cand for r in c},reverse=True):
        poss=[[r for r in v if floor<=r[0] and r[1]<=floor+10] for v in cand]
        if not all(poss):continue
        ceil=max(min(r[1] for r in v) for v in poss)
        return tuple(max((r for r in v if r[1]<=ceil),key=lambda z:(z[0],-z[1],z[2]))[2] for v in poss)
    return None
def proposals(frames,probes):
    # frames=(arrival,stamp,monotonic local order,opaque token);
    # probes=(arrival,send,echo,monotonic local order). Both already received.
    if not frames:return {m:[] for m in MODES}
    head=max(probes,key=lambda z:(z[1],z[0])) if probes else None
    active=[(o,*probe_bounds((s,c,r))) for r,s,c,o in probes]
    pa=-min(r-st for r,st,_,_ in frames)
    mid=(sum(probe_bounds((head[1],head[2],head[0])))/2 if head else None)
    out={m:[] for m in MODES}
    for r,st,seq,key in frames:
        for m,offset in (('R',0),('P',pa),('M',mid)):
            if offset is not None:out[m].append((st-offset,st-offset,key))
        z=envelope(seq,active)
        if z:out['G'].append((st-z[1],st-z[0],key))
    return out
class Received:
    def __init__(self,frames,probes):
        self.data=[sorted(frames),sorted(probes)]
        self.times=[[r[0] for r in z] for z in self.data]
    def at(self,now):
        rr=[]
        for typ,z in enumerate(self.data):
            sub=z[bisect_right(self.times[typ],now-(300 if typ==0 else 250)):bisect_right(self.times[typ],now)]
            one=[[] for i in range(3)]
            for a,c,*rest in sub:
                if typ==1 and rest[0]<now-200:continue
                one[c].append((a,*rest))
            rr.append(one)
        return zip(*rr)
def solver(frames,probes,ticks):
    recv=Received(frames,probes)
    for t in ticks:
        cs=[proposals(f,p) for f,p in recv.at(t)]
        yield {m:select([c[m] for c in cs],t) for m in MODES}
