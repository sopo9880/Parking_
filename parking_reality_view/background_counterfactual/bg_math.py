import numpy as np
from scipy.optimize import linear_sum_assignment
def crop(v,shape):
 h,w=shape[:2];x,y,X,Y=v[:4];return max(0,min(w,int(np.floor(x)))),max(0,min(h,int(np.floor(y)))),max(0,min(w,int(np.ceil(X)))),max(0,min(h,int(np.ceil(Y))))
def pair(a,b):
 a=np.asarray(a,float).reshape(-1,4);b=np.asarray(b,float).reshape(-1,4)
 if not (len(a) and len(b)):return np.zeros((len(a),len(b)))
 i=np.maximum(0,np.minimum(a[:,None,2:],b[:,2:])-np.maximum(a[:,None,:2],b[:,:2])).prod(2);u=(a[:,2:]-a[:,:2]).prod(1)[:,None]+(b[:,2:]-b[:,:2]).prod(1)-i;return i/np.maximum(u,1e-12)
def count(a,b,v=.5):
 mat=pair(a,b)>=v;i,j=linear_sum_assignment(-mat.astype(int));return int(mat[i,j].sum())
def build(imgs,bb):
 n,h,w,ch=imgs.shape;keep=np.ones((n,h,w),dtype=bool)
 for i,rects in enumerate(bb):
  for r in rects:
   x,y,X,Y=crop(r,(h,w));keep[i,y:Y,x:X]=False
 valid=keep.sum(0).astype(np.uint8);A=np.median(imgs,axis=0).astype(np.uint8);C=A.copy()
 import warnings
 with warnings.catch_warnings():
  warnings.simplefilter('ignore',category=RuntimeWarning)
  for y in range(0,h,12):
   z=imgs[:,y:y+12].astype(np.float32);z[~keep[:,y:y+12]]=np.nan;m=np.nanmedian(z,axis=0);ok=valid[y:y+12]>=15;C[y:y+12][ok]=np.rint(m[ok]).astype(np.uint8)
 best=int(np.argmin([np.abs(im.astype(np.int16)-A).sum() for im in imgs]));return A,C,valid,best
def available(r,valid):
 x,y,X,Y=crop(r,valid.shape);ss=valid[y:Y,x:X];return bool(ss.size and 5*np.sum(ss>=15)>=4*ss.size)
