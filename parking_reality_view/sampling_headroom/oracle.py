"""Fixed off-the-shelf HiGHS maximum coverage specification, not an online schedule."""
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
from itertools import permutations
import math
def measure(cells,z):return len(set().union(*(cells[t][j] for t,j in enumerate(z))))
def feasible(z,n):
 return len(z)==n and all(0<=k<3 for k in z) and all(len(set(z[t:t+6]))==3 for t in range(n-5))
def solve(cells):
 n=len(cells);ids=sorted(set().union(*(v for step in cells for v in step)));labels={k:i for i,k in enumerate(ids)};K=len(ids);nx=3*n;lo=[];hi=[];ii=[];jj=[];val=[]
 def row(pairs,a,b):
  r=len(lo);lo.append(a);hi.append(b)
  for j,w in pairs:ii.append(r);jj.append(j);val.append(w)
 for t in range(n):row([(3*t+j,1) for j in range(3)],1,1)
 for t in range(n-5):
  for j in range(3):row([(3*(t+x)+j,1) for x in range(6)],1,np.inf)
 contain=[[] for _ in ids]
 for t,step in enumerate(cells):
  for j,ss in enumerate(step):
   for k in ss:contain[labels[k]].append(3*t+j)
 for h,jj2 in enumerate(contain):row([(nx+h,1)]+[(j,-1) for j in jj2],-np.inf,0)
 A=coo_matrix((val,(ii,jj)),shape=(len(lo),nx+K)).tocsc();cost=np.r_[np.zeros(nx),-np.ones(K)]
 opt=milp(cost,integrality=np.r_[np.ones(nx),np.zeros(K)],bounds=Bounds(np.zeros(nx+K),np.ones(nx+K)),constraints=LinearConstraint(A,lo,hi),options={'time_limit':30.,'mip_rel_gap':0.})
 cyc=[[perm[t%3] for t in range(n)] for perm in permutations(range(3))];seen=[measure(cells,z) for z in cyc];z=cyc[int(np.argmax(seen))]
 if opt.x is not None:
  zz=opt.x[:nx].reshape(-1,3).argmax(axis=1).tolist()
  assert feasible(zz,n)
  if measure(cells,zz)>=measure(cells,z):z=zz
 ub=K if getattr(opt,'mip_dual_bound',None) is None else min(K,math.floor(-opt.mip_dual_bound+1e-5));hit=measure(cells,z);assert feasible(z,n) and max(seen)<=hit<=ub
 return z,dict(grid=K,fixed=seen[0],best_cyclic=max(seen),feasible=hit,bound=ub,certified=(hit==ub),solver_status=int(opt.status))

