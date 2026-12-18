import numpy as np,cv2

def windows(w,side):
 cw=int(.8*w);v=(0,w-cw);return v[side],v[1-side],cw

def common(xa,xb,cw,dx):
 lo=max(0,dx);hi=min(cw,cw+dx);return int(np.count_nonzero((xb+dx>=lo)&(xb+dx<hi))-np.count_nonzero((xa>=lo)&(xa<hi)))
def ref_common(xa,xb,cw,dx):return sum(0<=float(n)<cw and 0<=float(n)+dx<cw for n in xb)-sum(0<=float(n)<cw and 0<=float(n)-dx<cw for n in xa)
def points(boxes):
 a=np.asarray(boxes,float).reshape(-1,4);return (a[:,:2]+a[:,2:])/2

def estimate(a,b):
 orb=cv2.ORB_create(nfeatures=1200);aa,ad=orb.detectAndCompute(cv2.cvtColor(a,cv2.COLOR_BGR2GRAY),None);bb,bd=orb.detectAndCompute(cv2.cvtColor(b,cv2.COLOR_BGR2GRAY),None)
 if ad is None or bd is None:return None
 records=[]
 for m in cv2.BFMatcher(cv2.NORM_HAMMING,crossCheck=True).match(ad,bd):
    x,y=aa[m.queryIdx].pt;v,w=bb[m.trainIdx].pt
    if abs(y-w)<=3:records.append((x-v,y,w))
 if len(records)<12:return None
 s=np.array(records);keys=np.floor(s[:,0]/4).astype(int);u,n=np.unique(keys,return_counts=True);best=u[np.argmax(n)];dx=float(np.median(s[np.abs(keys-best)<=1,0]));s=s[np.abs(s[:,0]-dx)<=3];h=a.shape[0];
 if len(s)<12 or any(np.all(s[:,j]<h/2) or np.all(s[:,j]>=h/2) for j in (1,2)):return None
 return dx

