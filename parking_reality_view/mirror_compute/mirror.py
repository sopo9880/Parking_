import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
def flip(b,w):
 a=np.asarray(b,float).reshape(-1,4).copy();u=a[:,0].copy();a[:,0]=w-a[:,2];a[:,2]=w-u;return a
def match(a,b,t=.5):
 a=np.asarray(a,float).reshape(-1,4);b=np.asarray(b,float).reshape(-1,4)
 if not len(a) or not len(b):return {}
 v=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2);area=lambda q:np.maximum(q[:,2:]-q[:,:2],0).prod(1);den=area(a)[:,None]+area(b)-v;s=np.divide(v,den,out=np.zeros_like(v),where=den>0);i,j=linear_sum_assignment(np.where(s>=t,1+min(s.shape)+s,0),maximize=True);d={int(x):int(y) for x,y in zip(i,j) if s[x,y]>=t};assert len(d)==sum(maximum_bipartite_matching(csr_matrix(s>=t),perm_type='column')>=0);return d
def combine(o,f):
 o=np.asarray(o,float).reshape(-1,4);f=np.asarray(f,float).reshape(-1,4);m=match(o,f);used=set(m.values());return np.concatenate([o,f[[j for j in range(len(f)) if j not in used]]]),o[list(m)]

