"""No targets or photos. Each frame carries the set of observed local parking anchors."""
from bisect import bisect_right

def last(frames,t,horizon=None):
    mins=sorted(frames);i=bisect_right(mins,t)-1
    if i<0 or (horizon is not None and t-mins[i]>horizon):return None
    return mins[i],frames[mins[i]]

def vote(hold,values,positive_only=False):
    if not values or 0 in values and 1 in values:return hold
    state=values[0]
    return hold if positive_only and not state else state

def estimate(n,old,peer,links,sizes):
    pred={k:[] for k in 'HSACN'}
    for i in range(n):
        hold=int(i in old);strong=[];allv=[];shift=[]
        for c,j,source in links.get(i,[]):
            if c not in peer:continue
            val=int(j in peer[c]);allv.append(val);shift.append(int((j+1)%sizes[c] in peer[c]))
            if source=='S':strong.append(val)
        for k,v in zip('HSACN',(hold,vote(hold,strong),vote(hold,allv),vote(hold,allv,True),vote(hold,shift))):pred[k].append(v)
    return pred
