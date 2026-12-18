from itertools import combinations
from study import *
def scalar(ds,ms,pairs):
 a=0 if sum(ms)!=1 else ds[ms.index(True)]+1
 if len(ds)<2:return a,a
 strong=[j for j in ds if all(pairs[min(j,k),max(j,k)]==(0 if j<k else 1)for k in ds if j!=k)]
 assert len(strong)<=1;return a,strong[0]+1 if strong else 0
def main():
 data=src.inventory();q=rd(S/'photos.json');t=model();checks=duels=0;groups=[0]*4
 for iid in q:
  i=int(iid);r=data[i];b,m,_=src.packet(i,r);ins=[op.integral(v.p)for v in m];xs,ys,N,M,W=runmap(r,b,m,t)
  for k in range(4):
   ii=np.flatnonzero(N==k if k<3 else N>=k)
   if not len(ii):continue
   for ix in ii[np.linspace(0,len(ii)-1,min(7,len(ii)),dtype=int)]:
    row,col=np.unravel_index(ix,N.shape);x,y=xs[col],ys[row];ds=[j for j,a in enumerate(b)if a[0]<=x+.5<a[2] and a[1]<=y+.5<a[3]];ms=[bool(src.vals(m[j],np.array([x]),np.array([y]))[0])for j in ds];pairs={}
    for u,v in combinations(ds,2):
     f=np.hstack([op.single(b[j],m[j],ins[j],np.array([x]),np.array([y]))for j in(u,v)]);pairs[u,v]=int(op.pred(t,f)[0]);duels+=1
    a,w=scalar(ds,ms,pairs);assert(a,w,len(ds))==(M[row,col],W[row,col],N[row,col]);checks+=1;groups[k]+=1
 ck=dict(points=checks,duels=duels,points_by_stratum=groups,mismatches=0);wr(O/'independent_checks.json',ck);print(ck,flush=True)
if __name__=='__main__':main()

