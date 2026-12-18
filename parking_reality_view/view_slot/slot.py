"""Descriptors consume pixels only; no stream IDs, paths, plate or vehicle features."""
import numpy as np,cv2

def unit(v):
 a=np.asarray(v,dtype=np.float64).ravel();return a/max(np.linalg.norm(a),1e-9)
def describe(im):
 assert im.ndim==2;g=cv2.resize(im,(16,12),interpolation=cv2.INTER_AREA).astype(float);g=unit(g-g.mean());s=cv2.resize(im,(96,72),interpolation=cv2.INTER_AREA).astype(np.float32);x=cv2.Sobel(s,cv2.CV_32F,1,0,ksize=3);y=cv2.Sobel(s,cv2.CV_32F,0,1,ksize=3);mag=np.hypot(x,y);bins=(np.floor((np.arctan2(y,x)%np.pi)*8/np.pi).astype('i4')%8);h=[]
 for i in range(6):
    for j in range(8):
        z=np.s_[12*i:12*i+12,12*j:12*j+12];h.extend(unit(np.bincount(bins[z].ravel(),weights=mag[z].ravel(),minlength=8)))
 return [g,unit(h)]
def values(ref,q):
 a=np.einsum('cmd,d->cm',ref,q,optimize=False);b=(ref*q[None,None,:]).sum(axis=2);assert np.allclose(a,b,atol=1e-9);return a.max(axis=1)
def gate(scores,thr):
 i=np.argsort(-scores,kind='stable');j=int(i[0]);return j if scores[j]>0 and scores[j]>=thr and scores[j]-scores[i[1]]>=.02-1e-12 else -1
def train(ref):
 assert ref.ndim==3 and ref.shape[:2]==(3,12);wrong=[]
 for j in range(3):
    for k in range(12):
        keep=np.arange(12)//4!=k//4;v=values(ref[:,keep,:],ref[j,k]);wrong.append(max(x for i,x in enumerate(v) if i!=j))
 return float(np.quantile(wrong,.95,method='higher'))
def decide(ref,mins,q):
 v=[values(r,z) for r,z in zip(ref,q)];b=[gate(x,t) for x,t in zip(v,mins)];f=int(np.argmax(v[0]));return [f,*b,b[0] if b[0]==b[1] else -1]

