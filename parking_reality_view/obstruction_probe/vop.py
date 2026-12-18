import numpy as np
WEIGHTS=(np.arange(5)-2)*.08
def grid(a):
 a=np.asarray(a,float);lo=a[:,:2];di=a[:,2:]-lo;dxy=np.stack(np.meshgrid(WEIGHTS,WEIGHTS),-1).reshape(25,2)
 # normalized centre/offset before conversion; floor in source image coordinates
 return np.clip(np.floor(((lo+a[:,2:])[:,None,:]/2+di[:,None,:]*dxy)*[1280,720]),[0,0],[1279,719]).astype(int)
def warn(b):
 return b[:,12] & (b.sum(1)>=13)
def quota(b,n,ids):
 k=26*b[:,12].astype(int)+b.sum(1);return set(ids[j] for j in sorted(range(len(ids)),key=lambda j:(-k[j],ids[j]))[:n])
def maskhits(items,p,unpack):
 raw=np.zeros((720,1280),np.uint8)
 for m in items:
  x,y,w,h=m[:4]
  if w and h:raw[y:y+h,x:x+w]|=unpack(m)
 return raw[p[:,:,1],p[:,:,0]].astype(bool),raw[p[:,:,1],1279-p[:,:,0]].astype(bool)
def boxhits(boxes,p):
 x,y=p[...,0],p[...,1];out=np.zeros(x.shape,bool)
 for l,t,r,b in boxes:out|=(x>=l)&(x<r)&(y>=t)&(y<b)
 return out
def verified(p,zone):
 if zone is None:return np.ones(len(p),bool)
 x,y,w,h=zone;return np.all((p[:,:,0]>=x)&(p[:,:,0]<=x+w)&(p[:,:,1]>=y)&(p[:,:,1]<=y+h),axis=1)
def projected(p,annotations):
 import cv2
 sh=p.shape[:-1];pt=p.reshape(-1,2);ins=np.zeros(len(pt),bool)
 for a in annotations:
  for v in a['segmentation']:
   poly=np.asarray(v,np.float32).reshape(-1,2);lo=poly.min(0);hi=poly.max(0);cand=np.flatnonzero(~ins & ((pt>=lo)&(pt<=hi)).all(1))
   for i in cand:
    if cv2.pointPolygonTest(poly,tuple(map(float,pt[i])),False)>=0:ins[i]=True
 return ins.reshape(sh)

