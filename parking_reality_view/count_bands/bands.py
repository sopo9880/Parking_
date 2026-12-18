"""A,B counts only; preregistered rank uses integer arithmetic."""
import math
METHODS=('E','F','S','D','W')
def weight(k,c,a):return 1. if k=='F' else math.sqrt(c+1) if k=='S' else math.sqrt(c+1)+abs(c-a)
def quant(x):
    n=len(x);i=(29*(n+1)+29)//30
    return sorted(x)[i-1] if i<=n else float('inf')
def scales(rows):
    q={k:quant([abs(t-c)/weight(k,c,a) for unit,c,a,t in rows]) for k in ('F','S','D')}
    q['W']=max(quant([abs(t-c)/weight('D',c,a) for u,c,a,t in rows if u==g]) for g in sorted({r[0] for r in rows}));q['E']=0
    return q
def interval(k,c,a,q):
    if k=='E':return c,c
    r=q[k]*weight(k,c,a)
    if not math.isfinite(r):return 0,None
    return max(0,math.ceil(c-r-1e-10)),math.floor(c+r+1e-10)

