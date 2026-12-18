import numpy as np
from scipy.optimize import linear_sum_assignment
def edges(p,box):
    b=np.asarray(box,float).reshape(-1,4);p=np.asarray(p,float).reshape(-1,2);c=(b[:,:2]+b[:,2:])/2
    lim=np.minimum(4,.35*np.sqrt(np.prod(np.maximum(0,b[:,2:]-b[:,:2]),axis=1)))
    d=np.linalg.norm(p[:,None]-c[None],axis=2);ok=d<=lim+1e-10;return d,ok
def assoc(p,b):
    d,ok=edges(p,b)
    if not d.size:return []
    i,j=linear_sum_assignment(np.where(ok,d,10*(min(d.shape)+1)));return [(int(a),int(b)) for a,b in zip(i,j) if ok[a,b]]
def gates(m,pos,neg):
    b=np.asarray(m)<.5;t=np.array([bool(v) for v in pos]);v=np.array([len(i)>=2 for i in pos]);u=v&np.array([bool(n-p) for n,p in zip(neg,pos)])
    # A day on which any support for occupancy occurred is not an independent empty day.
    out=dict(B=b,T=b&t,V=b&v,U=b&u);q=np.zeros_like(b);ids=np.flatnonzero(b);ix=np.lexsort((ids,np.asarray(m)[ids]));q[ids[ix[:int(out['U'].sum())]]]=True;out['Q']=q;return out

