"""Camera-blind prediction rules. Coordinates never leave the local cache."""
import numpy as np
from scipy.optimize import linear_sum_assignment

def boxes(v):
    return np.asarray(v,dtype=float).reshape(-1,6)

def iou(a,b):
    a,b=np.asarray(a).reshape(-1,4),np.asarray(b).reshape(-1,4)
    delta=np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])
    inter=np.prod(np.maximum(0,delta),axis=2)
    area=lambda z: np.maximum(z[:,2:]-z[:,:2],0).prod(1)
    return inter/np.maximum(area(a)[:,None]+area(b)[None,:]-inter,1e-12)

def pairs(a,b,thr):
    ar=iou(a,b); i,j=linear_sum_assignment(np.where(ar>=thr, min(ar.shape)+1+ar,0),maximize=True)
    return [(int(p),int(q)) for p,q in zip(i,j) if ar[p,q]>=thr]

def zoom_merge(left,right,w):
    cw=(2*w)//3; off=w-cw
    a,b=boxes(left).copy(),boxes(right).copy()
    a=a[(a[:,0]+a[:,2])/2 < cw-.02*cw]; b=b[(b[:,0]+b[:,2])/2 > .02*cw]
    b[:,[0,2]]+=off
    a=np.vstack((a,b)); keep=[]
    for k in np.argsort(-a[:,4],kind='stable'):
        if not keep or iou(a[k:k+1,:4],a[keep,:4]).max()<.50:keep.append(k)
    return a[keep]

def fuse(d,f,z):
    d,f,z=map(boxes,(d,f,z))
    p=pairs(f[:,:4],z[:,:4],.50)
    def append(base):
        free=~(iou(base[:,:4],d[:,:4])>=.35).any(1)
        return np.vstack((d,base[free]))
    return append(z[[j for i,j in p]]),append(f),p

def distinct(ref,d,f,z,p):
    ref=np.asarray(ref)[:4]; d,f,z=map(boxes,(d,f,z))
    center=(ref[:2]+ref[2:])/2; aa=np.prod(ref[2:]-ref[:2])
    contain=(d[:,:2]<=center).all(1)&(d[:,2:4]>=center).all(1)&(np.prod(d[:,2:4]-d[:,:2],axis=1)>=1.5*aa)
    base=d[contain]
    fq=iou(f[:,:4],ref[None])[:,0]>=.35; zq=iou(z[:,:4],ref[None])[:,0]>=.35
    small=[i for i,j in p if fq[i] and zq[j]]
    big=set(np.flatnonzero((iou(f[:,:4],base[:,:4])>=.35).any(1)))
    return dict(full=bool(fq.any()),crop=bool(zq.any()),both=bool(small),parent=bool(big),
                pair=any(any(j!=i for j in big) for i in small))

