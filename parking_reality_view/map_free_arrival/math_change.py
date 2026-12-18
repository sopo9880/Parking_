import numpy as np
from scipy.optimize import linear_sum_assignment
def boxes(a):return np.asarray(a,float).reshape(-1,4)
def match(a,b):
    a,b=boxes(a),boxes(b)
    d=np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]);inter=np.maximum(d,0).prod(2);union=(a[:,2:]-a[:,:2]).prod(1)[:,None]+(b[:,2:]-b[:,:2]).prod(1)[None,:]-inter
    ov=np.divide(inter,union,out=np.zeros_like(inter),where=union>0);w=np.where(ov>=.5,min(ov.shape)+1+ov,0);ii,jj=linear_sum_assignment(-w);return {int(i):int(j) for i,j in zip(ii,jj) if w[i,j]>0}
def rect(b,scale,shape):
    l,t,r,d=b;w=(r-l)*scale/2;h=(d-t)*scale/2;x=(l+r)/2;y=(t+d)/2
    return max(0,int(np.floor(x-w))),max(0,int(np.floor(y-h))),min(shape[1],int(np.ceil(x+w))),min(shape[0],int(np.ceil(y+h)))
def visual(diff,box):
    large=rect(box,1.4,diff.shape);whole=rect(box,1.,diff.shape);inner=rect(box,.6,diff.shape);L,T,R,B=large
    ring=np.ones((B-T,R-L),bool);l,t,r,b=whole;ring[t-T:b-T,l-L:r-L]=False;l,t,r,b=inner
    a=diff[t:b,l:r];z=diff[T:B,L:R][ring]
    if a.size==0 or z.size<24:return False,None
    off=np.median(z);v=float(np.median(np.abs(a-off)));w=float(np.median(np.abs(z-off)))
    return bool(v>=max(8,1.5*w)),[float(off),v,w]

