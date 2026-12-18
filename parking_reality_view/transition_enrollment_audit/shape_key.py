from math import log
def canonical(coords):
    p=[(round(float(x),3),round(float(y),3)) for x,y in zip(coords[::2],coords[1::2])]
    if p and p[-1]==p[0]:p.pop()
    if len(p)<3:return None
    turns=[]
    for v in [p,p[::-1]]:
        for i,t in enumerate(v):
            if t==min(v):turns.append(tuple(v[i:]+v[:i]))
    return min(turns)
def area(q):return abs(sum(x*y2-y*x2 for (x,y),(x2,y2) in zip(q,q[1:]+q[:1])))/2
def pick_control(event,stable,key):
    if not stable:return None
    return min(stable,key=lambda s:(abs(log(area(s)/area(event))),key(s)))

