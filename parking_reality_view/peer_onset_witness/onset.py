"""Pure causal event decisions: no target annotation or human map."""
from bisect import bisect_right
def latest(times,t):
    j=bisect_right(times,t)-1
    return times[j] if j>=0 and t-times[j]<=5 else None
def pairs(times):
    return [(a,b) for a,b in zip(times,times[1:]) if 10<=b-a<=35]
def peer_state(src,tri,c,day,a,b):
    out={}
    for other in tri:
        if other==c:continue
        obs=src.get((other,day),{});seq=sorted(obs);x=latest(seq,a);y=latest(seq,b)
        if x is not None and y is not None and x!=y:out[other]=(obs[x],obs[y])
    return out
def evidence(anchors,peers,sizes,shift=0):
    q=[(j+shift)%sizes[k] in peers[k][i] for k,j in sorted(set(anchors)) if k in peers for i in (0,1)]
    return bool(q),bool(q) and all(q[1::2]),bool(q) and not any(q[::2]) and all(q[1::2])
def decide(prev,now,units,peers,sizes):
    own=now and not prev
    paired,static,start=evidence(units,peers,sizes)
    shifted=evidence(units,peers,sizes,1)[2]
    return (own,own or (not prev and not now and static),own or (not prev and not now and start),own or (not prev and not now and shifted),paired)
