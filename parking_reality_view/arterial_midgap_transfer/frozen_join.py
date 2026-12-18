import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
ARMS='NVUO'
def fields(x):
 x=np.asarray(x,float)
 if x.ndim!=3 or x.shape[1:]!=(2,2) or not np.isfinite(x).all():raise ValueError('finite two-point fragments')
 return x
def assign(d,cost=12.):
 n,m=d.shape;ans=np.full(n,-1,int)
 if not n or not m:return ans
 mat=np.hstack([d,np.full((n,n),cost)]);i,j=linear_sum_assignment(mat)
 for a,b in zip(i,j):
    if b<m and d[a,b]<cost:ans[a]=b
 return ans
def pairing(a,b):
 a=fields(a);b=fields(b);x=a[:,1];v=x-a[:,0];z=b[:,0];w=b[:,1]-z
 raw=cdist(x,z);ds=(cdist(x+4*v,z)+cdist(x,z-4*w))/2
 n=assign(raw);s=assign(ds);u=s.copy()
 for i,j in enumerate(s):
    if j<0:continue
    alt=min(12.,np.min(np.delete(ds[i,:],j),initial=np.inf),np.min(np.delete(ds[:,j],i),initial=np.inf))
    if alt-ds[i,j]<2:u[i]=-1
 return dict(N=n,V=s,U=u)
def middle(a,b):return (a[1]+b[0])/2+.5*((a[1]-a[0])-(b[1]-b[0]))
def readfr(x,t,step):
 offs=(-5,0)if step=='start'else(20,25);b=x[[t+offs[0],t+offs[1]]].transpose(1,0,2);ids=np.flatnonzero(np.isfinite(b).all(axis=(1,2)));return ids,b[ids].copy()
def observed(x,t,cond,rng):
 a,aa=readfr(x,t,'start');b,bb=readfr(x,t,'end');pa=rng.permutation(len(a));pb=rng.permutation(len(b));a,aa=a[pa],aa[pa];b,bb=b[pb],bb[pb]
 if cond=='S':
    keep=rng.random(len(b))>=.2;b,bb=b[keep],bb[keep];aa+=rng.normal(0,.2,aa.shape);bb+=rng.normal(0,.2,bb.shape)
 return a,aa,b,bb
def summ(rows):
 z={}
 for c in 'CS':
    z[c]={}
    for a in ARMS:
       tot={k:sum(r[c][a][k]for r in rows)for k in rows[0][c][a]};assert tot['n']==tot['joint']+tot['right_far']+tot['wrong']+tot['hold'] and 0<=tot['wrong_near']<=tot['wrong'];z[c][a]=tot
 def frac(c,a):r=z[c][a];return r['joint']/max(1,r['n'])
 v=z['S']['V'];u=z['S']['U'];o=z['S']['O'];flags=[frac('C','V')>=frac('C','N')+.1,frac('S','V')>=frac('S','N')+.1,v['wrong']<=.02*(v['n']-v['hold']),v['joint']>=.90*o['joint'],u['wrong']<=.5*v['wrong'],u['joint']>=.95*v['joint']]
 return {'all':z,'criteria':flags}
