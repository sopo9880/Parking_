import numpy as np,math
def order(t):return [(t+i)%3 for i in range(3)]
def choose(boxes,wh,t):
 ranks=[];n=[]
 for b,(w,h) in zip(boxes,wh,strict=True):
    q=np.asarray(b,float).reshape(-1,4);n.append(len(q));side=np.sqrt(np.maximum(q[:,2:]-q[:,:2],0).prod(1))/math.hypot(w,h);ranks.append(float(np.quantile(side,.25)) if len(q) else float('inf'))
 r=order(t);return dict(R=r[0],D=max(r,key=lambda i:n[i]),S=min(r,key=lambda i:ranks[i]))
def bundles():
 a=[(ds,j) for j in range(96) for ds in ('pucpr','ufpr04')];g=[]
 for t in range(64):
    s=a[3*t:3*t+3];r=t%3;g.append(s[r:]+s[:r])
 assert len(set(p for row in g for p in row))==192;return g
def select(arm,t,rr,oo,hh,yy):
 if arm=='N':return [-1,-1,-1]
 if arm=='W':return [0,1,2]
 k=min(order(t),key=lambda j:abs(hh[j]-yy[j])-abs(oo[j]-yy[j])) if arm=='Q' else rr[arm]
 return [k]

