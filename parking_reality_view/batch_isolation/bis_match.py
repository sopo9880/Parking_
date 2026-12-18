import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
def matches(a,b,t):
    a=np.array(a,float).reshape(-1,4);b=np.array(b,float).reshape(-1,4)
    if not len(a) or not len(b):return {}
    sz=lambda z:np.maximum(z[...,0],0)*np.maximum(z[...,1],0)
    ar=sz(a[:,2:]-a[:,:2]);br=sz(b[:,2:]-b[:,:2]);q=sz(np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]));den=ar[:,None]+br[None,:]-q;z=np.divide(q,den,out=np.zeros_like(q),where=den>0)
    a0,b0=linear_sum_assignment(np.where(z>=t,1+min(z.shape)+z,0),maximize=True);mm={int(i):int(j) for i,j in zip(a0,b0) if z[i,j]>=t};assert len(mm)==np.count_nonzero(maximum_bipartite_matching(csr_matrix(z>=t),perm_type='column')>=0);return mm
def stability(a,b):
    return dict(first=len(a),other=len(b),paired=len(matches(a,b,.75)),count_changed=int(len(a)!=len(b)),n=1)

