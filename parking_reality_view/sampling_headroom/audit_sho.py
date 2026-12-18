"""Independent positive-penalty formulation minimizes total missed identities."""
from sho_io import *
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import lil_matrix
from itertools import permutations,product
import numpy as np,math
def minst(vv):
 n=len(vv);ids=sorted(set().union(*(v for row in vv for v in row)));m=len(ids);idpos={k:i for i,k in enumerate(ids)}
 # Variable order: all miss indicators first, then one block of dates for each camera.
 A=lil_matrix((n+3*max(0,n-5)+m,m+3*n));lo=np.ones(A.shape[0]);hi=np.full(A.shape[0],np.inf);hi[:n]=1.
 for i in range(n):
  for c in range(3):A[i,m+n*c+i]=1
 a=n
 for c in range(3):
  for i in range(n-5):
   A[a,m+c*n+i:m+c*n+i+6]=1;a+=1
 for j in range(m):A[a+j,j]=1
 for i,row in enumerate(vv):
  for c,v in enumerate(row):
   for k in v:A[a+idpos[k],m+c*n+i]=1
 opt=milp(np.r_[np.ones(m),np.zeros(3*n)],bounds=Bounds(0,1),integrality=np.ones(m+3*n),constraints=LinearConstraint(A.tocsr(),lo,hi),options={'mip_rel_gap':0.,'time_limit':30.});assert opt.x is not None
 z=opt.x[m:].reshape(3,n).argmax(0).tolist();v=len(set(x for t,c in enumerate(z) for x in vv[t][c]));assert all(set(z[t:t+6])=={0,1,2} for t in range(n-5)) and v<=m
 head=math.floor(m-float(opt.mip_dual_bound)+1e-5);return v,head
def main():
 data=np.loadtxt(F,usecols=(0,1,2,5,6));data=data[(data[:,3]>0)&(data[:,4]>0)&(data[:,2]>=4951)&(data[:,2]<=9000)];res=json.loads((O/'results.json').read_bytes());stored=json.loads((C/'oracle-schedules.json').read_bytes());assert sha(C/'oracle-schedules.json')==res['local_schedule_sha'];total=0;cert=0
 for v in res['rows']:
  cams=[int(x) for x in v['trio']];ints=list(range(330,600,v['period']));tag=lambda k,c:(int(c),int(k)) if v['objective']=='P' else int(k)
  den={tag(k,c) for c,k,j,_,_ in data if int(c) in cams};vv=[]
  for t in ints:
   r=data[data[:,2]==1+t*15];vv.append([{tag(k,cc) for cc,k,j,w,h in r if cc==c} for c in cams])
  tok=v['trio']+'-'+str(v['period'])+'-'+v['objective'];s=stored[tok];func=lambda z:len(set(k for i,c in enumerate(z) for k in vv[i][c]));cyc=[func([p[i%3] for i in range(len(vv))]) for p in permutations(range(3))];g=set().union(*(ss for row in vv for ss in row))
  assert sum(len(set(s[i:i+6]))==3 for i in range(len(s)-5))==len(s)-5 and len(s)==v['opportunities']==len(vv)
  assert (len(den),len(g),cyc[0],max(cyc),func(s))==(v['all_15hz'],v['grid'],v['fixed'],v['best_cyclic'],v['feasible'])
  x,y=minst(vv);assert x==y==v['feasible']==v['bound'];cert+=1;total+=len(s)
 out=dict(mismatches=0,independently_proved_optima=cert,actual_read_choices=total);dump(O/'audit.json',out);print(out)
if __name__=='__main__':main()
