from collections import Counter
from itertools import combinations
import numpy as np
def region(a,xs,ys):
 l,r=np.searchsorted(xs+.5,[a[0],a[2]]);t,b=np.searchsorted(ys+.5,[a[1],a[3]]);return (int(l),int(t),int(r),int(b))
def rows(ro,xs,ys):
 l,t,r,b=ro;x,y=np.meshgrid(xs[l:r],ys[t:b]);return x.ravel(),y.ravel()
def intersect(a,b):return max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])
def okay(q):return q[0]<q[2] and q[1]<q[3]
def slices(q):return np.s_[q[1]:q[3],q[0]:q[2]]
def maps(shape,boxes,bit,duel,stride=4):
 h,w=shape;xs=np.arange(0,w,stride);ys=np.arange(0,h,stride);sz=(len(ys),len(xs));N=np.zeros(sz,np.int16);K=N.copy();M=N.copy();R=[region(a,xs,ys)for a in boxes];WINS=[np.zeros((max(0,b-t),max(0,r-l)),np.int16)for l,t,r,b in R];assert len(boxes)<32000
 for i,ro in enumerate(R):
  if not okay(ro):continue
  sub=slices(ro);x,y=rows(ro,xs,ys);mr=bit(i,x,y).reshape(N[sub].shape);N[sub]+=1;K[sub]+=mr;M[sub][mr]=i+1
 M[K!=1]=0;W=np.where(N<2,M,0).astype(np.int16)
 for i,j in combinations(range(len(R)),2):
  ro=intersect(R[i],R[j])
  if not okay(ro):continue
  x,y=rows(ro,xs,ys);v=duel(i,j,x,y).reshape(ro[3]-ro[1],ro[2]-ro[0])
  for idx,n in [(i,0),(j,1)]:
   l,t,_,_=R[idx];WINS[idx][ro[1]-t:ro[3]-t,ro[0]-l:ro[2]-l]+=v==n
 for i,ro in enumerate(R):
  if not okay(ro):continue
  sl=slices(ro);yes=(N[sl]>=2)&(WINS[i]==N[sl]-1);assert not np.any(W[sl][yes]);W[sl][yes]=i+1
 assert np.all((M==W)|(N>=2));return xs,ys,N,M,W
def aggregate(records):
 tab={k:Counter()for k in ('0','1','2','3+')};flow=Counter()
 for z in records.values():
  flow.update(z['flow'])
  for k,r in z['strata'].items():tab[k].update(r)
 total=dict(sum(tab.values(),Counter()));c=total;ng=sum(z['flow'].get('labeled',0)>0 for z in records.values());good=sum(sum(w.get('W_right',0)for w in z['strata'].values())>sum(w.get('M_right',0)for w in z['strata'].values())for z in records.values());gates=[100*(c['W_right']-c['M_right'])>=c['unique'],c['W_unmarked_claim']<=c['M_unmarked_claim'],4*good>=3*ng,10*c['W_right']>=9*c['unique'],10*c['W_right']>=9*c['W_assigned'],tab['3+']['W_right']>tab['3+']['M_right']];return dict(total=total,strata={k:dict(r)for k,r in tab.items()},flow=dict(flow),groups_improved=good,groups_scored=ng,gates=gates)

