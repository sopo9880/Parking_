import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
def grid(first,second,margin,depth,rgb):
 h,w=first.shape;u=first[::2,::2];v=second[::2,::2];m=margin[::2,::2];z=depth[::2,::2].astype(float);a,b=np.quantile(depth,[.05,.95]);z=np.clip((z-a)/max(b-a,1e-12),0,1);col=rgb[::2,::2].astype(float)/255;g=np.isin(u,[6,11])|(np.isin(v,[6,11])&(m<=np.log(3)));g&=(np.arange(0,h,2)[:,None]/h>=.30);s=[np.flatnonzero(g&(u==t)&(m>=np.log(9))) for t in (6,11)];ij=np.arange(u.size).reshape(u.shape);l=[];r=[];weights=[]
 for A,B in [(np.s_[:-1,:],np.s_[1:,:]),(np.s_[:,:-1],np.s_[:,1:])]:
  good=g[A]&g[B];l.append(ij[A][good]);r.append(ij[B][good]);weights.append(1+12*np.abs(col[A]-col[B]).mean(axis=-1)[good]+8*np.abs(z[A]-z[B])[good])
 return u.shape,np.concatenate(l),np.concatenate(r),np.concatenate(weights),s
def answer(shape,l,r,c,seeds,flat,h,w,semantic):
 ids=(flat//w//2)*shape[1]+flat%w//2;graph=csr_matrix((np.r_[c,c],(np.r_[l,r],np.r_[r,l])),shape=(np.prod(shape),np.prod(shape)));s=[]
 for k in seeds:
  dist=dijkstra(graph,directed=True,indices=k,min_only=True) if len(k) else np.full(np.prod(shape),np.inf);s.append(dist[ids])
 a,b=s;ok=np.isfinite(a)&np.isfinite(b);a=np.where(ok,a,0);b=np.where(ok,b,0);return np.where(ok&(((semantic==1)&(a+2<=b))|((semantic==0)&(b+2<=a))),semantic,-1).astype('int8')
def quota(rule,s,margin,typed=True):
 out=np.full(s.shape,-1,'int8')
 for typ in ([0,1] if typed else [-1]):
  idx=np.flatnonzero(s==typ) if typ>=0 else np.arange(len(s));n=np.count_nonzero(rule[idx]>=0);take=idx[np.argsort(-margin[idx],kind='stable')[:n]];out[take]=s[take]
 return out

