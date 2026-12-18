import numpy as np
from scipy.optimize import linear_sum_assignment
def moments(mask):
 y,x=np.nonzero(np.asarray(mask));x=x.astype(np.int64);y=y.astype(np.int64)
 return [len(x),int(x.sum()),int(y.sum()),int(x@x),int(x@y),int(y@y)]
def elong(m):
 n,x,y,xx,xy,yy=m
 if n<10:return None
 cov=np.array([[n*xx-x*x,n*xy-x*y],[n*xy-x*y,n*yy-y*y]],float)
 a,b=np.linalg.eigvalsh(cov)
 return float(np.sqrt(b/a)) if a>1e-7 else None
def boxelong(b):
 w,h=b[2]-b[0],b[3]-b[1]
 return max(w,h)/min(w,h) if min(w,h)>0 else None
def match(bb,tt):
 a=np.asarray(bb,float).reshape(-1,4);b=np.asarray(tt,float).reshape(-1,4)
 if not len(a) or not len(b):return {}
 wh=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]));over=wh.prod(axis=-1);den=(a[:,2:]-a[:,:2]).prod(axis=1)[:,None]+(b[:,2:]-b[:,:2]).prod(axis=1)-over;val=np.divide(over,den,out=np.zeros_like(den),where=den>0);ok=val>=.5
 i,j=linear_sum_assignment(np.where(ok,-(min(len(a),len(b))+1+val),0));return {int(x):int(y) for x,y in zip(i,j) if ok[x,y]}
def methods(rows):
 return {k:[i for i,(c,b,m) in enumerate(rows) if { 'C':c==2,'S':c==5,'G':c==5 or (c==7 and (elong(m) or 0)>=2.2),'W':c==5 or (c==7 and (boxelong(b) or 0)>=2.2),'T':c in (5,7),'U':c in (2,5),'V':c in (2,5,7)}[k]] for k in 'CSGWTUV'}

