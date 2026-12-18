import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as window
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
METHODS='ATNM';HZ=25
def definitions(x):
 x=np.asarray(x,float);n=len(x);out={k:np.full(n,-1,dtype=np.int8) for k in METHODS};
 if n<11:return out
 ok=window(np.isfinite(x).all(1),11).all(1);step=np.linalg.norm(np.diff(x,axis=0),axis=1)*25;w=window(step,10);arc=w.mean(axis=1);net=np.linalg.norm(x[10:]-x[:-10],axis=1)/.4;assert np.all(net[ok]<=arc[ok]+1e-8)
 for k,v in zip(METHODS,[step[9:],arc,net,np.median(w,axis=1)]):out[k][10:][ok]=(v[ok]<=.25).astype('i1')
 for t in np.flatnonzero(ok)[::251]:
    ds=[float(np.hypot(*(x[j+1]-x[j]))*25) for j in range(t,t+10)];direct=np.hypot(*(x[t+10]-x[t]))/.4;vals=[ds[-1],sum(ds)/10,direct,(sorted(ds)[4]+sorted(ds)[5])/2];assert all((v<=.25)==bool(out[k][t+10]) or abs(v-.25)<1e-7 for k,v in zip(METHODS,vals))
 return out
def paired(p,q):
 if not p or not q:return 0
 a=np.array(p,int);b=np.array(q,int);inter=np.maximum(0,np.minimum(a[:,1,None],b[:,1])-np.maximum(a[:,0,None],b[:,0])+1);union=(a[:,1]-a[:,0]+1)[:,None]+(b[:,1]-b[:,0]+1)[None,:]-inter;adj=2*inter>=union;cnt=int(np.sum(maximum_bipartite_matching(csr_matrix(adj),perm_type='column')>=0));owner={}
 def dfs(i,seen):
    for j in np.flatnonzero(adj[i]):
        if j in seen:continue
        seen.add(j)
        if j not in owner or dfs(owner[j],seen):owner[j]=i;return True
    return False
 assert cnt==sum(dfs(i,set()) for i in range(len(a)));return cnt

