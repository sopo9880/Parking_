"""Estimate only a global SIM(2) on two grayscale images. No access to injected transform."""
import cv2,numpy as np
cv2.setNumThreads(1)
def points(shape):
 h,w=shape;return np.array([(w*x,h*y) for x in (.2,.5,.8) for y in (.2,.5,.8)],np.float64)
def at(m,p):return p@m[:,:2].T+m[:,2]
def fit(a,b):
 if len(a)<6:return None,None
 cv2.setRNGSeed(38107);m,keep=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=2.,maxIters=2000,confidence=.995,refineIters=10)
 if m is None or not np.isfinite(m).all() or keep.sum()<6:return None,None
 s=np.linalg.norm(m[:,0])
 if not .75<s<1.30:return None,None
 return m,keep.ravel().astype(bool)
def features(img,method):
 h,w=img.shape;border=np.zeros_like(img);u=max(1,round(w*.06));v=max(1,round(h*.06));border[v:h-v,u:w-u]=255
 f=cv2.ORB_create(nfeatures=850) if method=='O' else cv2.SIFT_create(nfeatures=850)
 ks,desc=f.detectAndCompute(img,border)
 return np.array([k.pt for k in ks],np.float32).reshape(-1,2),desc
def matches(a,b,orb):
 ka,da=a;kb,db=b
 if da is None or db is None or len(da)<2 or len(db)<2:return np.zeros((0,2),np.float32),np.zeros((0,2),np.float32)
 bf=cv2.BFMatcher(cv2.NORM_HAMMING if orb else cv2.NORM_L2)
 f=bf.knnMatch(da,db,k=2);back=bf.match(db,da);rev={m.queryIdx:m.trainIdx for m in back}
 pairs=[(m.queryIdx,m.trainIdx) for m,n in f if m.distance<.77*n.distance and rev.get(m.trainIdx)==m.queryIdx]
 if not pairs:return ka[:0],kb[:0]
 x,y=np.array(pairs).T;return ka[x],kb[y]
def solve(a,b,shape,guard=False,drop=None):
 h,w=shape
 if drop is not None and len(a):
    xy=np.rint(a).astype(int);kept=~drop[xy[:,1].clip(0,h-1),xy[:,0].clip(0,w-1)].astype(bool);a=a[kept];b=b[kept]
 m,k=fit(a,b)
 if m is None:return None
 if not guard:return m
 cell=(a[:,0]*4/w).astype(int).clip(0,3)+4*(a[:,1]*4/h).astype(int).clip(0,3)
 if k.sum()<12 or len(np.unique(cell[k]))<5 or np.ptp(a[k,0])<w*.3 or np.ptp(a[k,1])<h*.3:return None
 parity=(cell%4+cell//4)%2
 m1,_=fit(a[parity==0],b[parity==0]);m2,_=fit(a[parity==1],b[parity==1])
 if m1 is None or m2 is None:return None
 if np.max(np.linalg.norm(at(m1,points(shape))-at(m2,points(shape)),axis=1))>2:return None
 return m

