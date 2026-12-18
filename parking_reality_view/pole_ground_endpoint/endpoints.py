import numpy as np,cv2
from scipy.optimize import linear_sum_assignment
def tips(raw):
 n,lb,st,_=cv2.connectedComponentsWithStats(raw.astype(np.uint8),connectivity=8);H,W=lb.shape;pts=[]
 for i in range(1,n):
  l,t,w,h,p=st[i]
  if p<12 or h<8 or h<w:continue
  y=int(t+h-1);xx=np.where(lb[y-1:y+1,l:l+w]==i)[1];x=int(l+np.floor(np.median(xx)))
  if x>=3 and x+3<W and y+6<H:pts.append((x,y))
 return sorted(pts,key=lambda p:(p[1],p[0]))
def around(a,x,y):return int(a[y+1:y+7,x-3:x+4].sum())
def choose(pts,ground):
 w=ground.shape[1];ix=list(range(len(pts)));g=[i for i,(x,y) in enumerate(pts) if around(ground,x,y)>=21];n=len(g);y=sorted(ix,key=lambda i:(-pts[i][1],pts[i][0],i))[:n];m=sorted(ix,key=lambda i:(-around(ground,w-1-pts[i][0],pts[i][1]),i))[:n];return dict(A=ix,G=g,Y=sorted(y),M=sorted(m))
def pair(a,b):
 if not a or not b:return {}
 x=np.linalg.norm(np.array(a)[:,None,:]-np.array(b)[None,:,:],axis=2);ok=x<=6
 # Stable tie order; comparable maximum-match and distance choices hashed in tests/audit.
 y,z=linear_sum_assignment(np.where(ok,x,1e5));return {int(i):int(j) for i,j in zip(y,z) if ok[i,j]}
def category(gt,x,y):
 g=gt[y+1:y+7,x-3:x+4];return 'pos' if np.isin(g,[3,4]).sum()>=21 else 'unknown' if (g==11).sum()>=21 else 'neg'

