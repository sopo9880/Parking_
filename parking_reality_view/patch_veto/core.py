"""One-step image veto; no labels, IDs or camera-specific rules."""
import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment
def matrix(a,b):
    a=np.array(a,float).reshape(-1,4);b=np.array(b,float).reshape(-1,4)
    inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2)
    area=lambda z:np.maximum(0,z[:,2:]-z[:,:2]).prod(1)
    return inter/np.maximum(1e-9,area(a)[:,None]+area(b)-inter)
def match(a,b,thr):
    q=matrix(a,b);ii,jj=linear_sum_assignment(np.where(q>=thr,min(q.shape)+1+q,0),maximize=True)
    return [(int(i),int(j)) for i,j in zip(ii,jj) if q[i,j]>=thr]
def patch(a,b,box,shift,mirror=False):
    h,w=a.shape;x,y,X,Y=box
    if mirror:x,X=w-X,w-x
    x,X=np.clip([int(np.floor(x)),int(np.ceil(X))],0,w);y,Y=np.clip([int(np.floor(y)),int(np.ceil(Y))],0,h)
    if X-x<4 or Y-y<4:return 'invalid'
    arr=lambda z:cv.resize(z[y:Y,x:X].astype(np.float32),(8,8),interpolation=cv.INTER_AREA)
    return 'changed' if np.count_nonzero(np.abs(arr(b)-arr(a)-shift)>12)>=13 else 'static'
def step(previous,current,a,b):
    pair=match(previous,current,.35)
    oo={i for i,_ in pair};nn={j for _,j in pair}
    shift=float(np.median(b[::4,::4].astype(float)-a[::4,::4]))
    cand=[]
    for mark,arr,skip in [('old',previous,oo),('new',current,nn)]:
        for i,bb in enumerate(arr):
            if i not in skip:
                cand.append((mark,bb,patch(a,b,bb,shift),patch(a,b,bb,shift,True)))
    out={}
    for arm,idx in [('P',2),('M',3),('H',None)]:
        out[arm]=[current[j] for _,j in pair]
        for item in cand:
            hold=idx is None or item[idx]=='static'
            if (item[0]=='old')==hold: out[arm].append(item[1])
    return out,[[tag,stat,mir] for tag,_,stat,mir in cand]
