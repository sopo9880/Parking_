"""Inputs are grid counts, not persistent object identifiers."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
def bins(points,roi,k):
    x,y,u,v=roi;a=np.zeros(k*k,int)
    for px,py in points:
        if x<=px<u and y<=py<v:a[min(k-1,int(k*(py-y)/(v-y)))*k+min(k-1,int(k*(px-x)/(u-x)))]+=1
    return a
def nb(a,b,k):return max(abs(a%k-b%k),abs(a//k-b//k))<=1
def match_units(loss,gain,k):
    l=[i for i,n in enumerate(loss) for _ in range(n)];g=[i for i,n in enumerate(gain) for _ in range(n)];owner=[-1]*len(g)
    def augment(u,seen):
        for v,j in enumerate(g):
            if v not in seen and nb(l[u],j,k):
                seen.add(v)
                if owner[v]<0 or augment(owner[v],seen):owner[v]=u;return True
        return False
    return sum(augment(u,set()) for u in range(len(l)))
def flow(loss,gain,k):
    ix=np.flatnonzero(loss);jx=np.flatnonzero(gain);n,m=len(ix),len(jx)
    if not n or not m:return 0
    z=n+m+1;cap=np.zeros((z+1,z+1),dtype=np.int64)
    for a,i in enumerate(ix):
        cap[0,a+1]=loss[i]
        for b,j in enumerate(jx):
            if nb(i,j,k):cap[a+1,n+b+1]=min(loss[i],gain[j])
    for b,j in enumerate(jx):cap[n+b+1,z]=gain[j]
    return int(maximum_flow(csr_matrix(cap),0,z).flow_value)
def methods(a,b,roi):
    out={};nflow=None
    for k,s in ((1,'G'),(4,'Q'),(8,'F')):
        d=bins(b,roi,k)-bins(a,roi,k);plus=np.maximum(d,0);neg=np.maximum(-d,0);out[s]=(int(plus.sum()),int(neg.sum()))
        if k==8:
            nflow=flow(neg,plus,k);assert nflow==match_units(neg,plus,k)
            out['J']=tuple(x-nflow for x in out[s])
    for i in (0,1):assert out['G'][i]<=out['Q'][i]<=out['F'][i] and out['G'][i]<=out['J'][i]<=out['F'][i]
    assert len({a-b for a,b in out.values()})==1
    return out,nflow

