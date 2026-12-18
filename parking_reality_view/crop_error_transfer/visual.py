import cv2,numpy as np
from scipy.optimize import minimize
from scipy.special import expit
def desc(im,b):
 h,w=im.shape[:2];x,y,r,v=map(float,b);dx,dy=(r-x)*.125,(v-y)*.125;x0,y0=max(0,int(np.floor(x-dx))),max(0,int(np.floor(y-dy)));x1,y1=min(w,int(np.ceil(r+dx))),min(h,int(np.ceil(v+dy)));a=im[y0:y1,x0:x1]
 assert a.size;scale=32/max(a.shape[:2]);ww,hh=min(32,max(1,round(scale*a.shape[1]))),min(32,max(1,round(scale*a.shape[0])));bg=np.full((32,32,3),127,np.uint8);yy,xx=(32-hh)//2,(32-ww)//2;bg[yy:yy+hh,xx:xx+ww]=cv2.resize(a,(ww,hh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
 grey=cv2.cvtColor(bg,cv2.COLOR_BGR2GRAY).astype(np.float64)/255.;dy,dx=np.gradient(grey);mag=np.hypot(dx,dy);ang=np.minimum(8,((np.arctan2(dy,dx)%np.pi)*(9/np.pi)).astype(int));f=[]
 for y in range(0,32,8):
    for x in range(0,32,8):
       a=mag[y:y+8,x:x+8];q=ang[y:y+8,x:x+8];h=np.bincount(q.ravel(),weights=a.ravel(),minlength=9);f.extend((h/(np.linalg.norm(h)+1e-8)).tolist())
 hsv=cv2.cvtColor(bg,cv2.COLOR_BGR2HSV)
 for j,maxv in enumerate((180,256,256)):f.extend((np.bincount((hsv[:,:,j].astype(np.int32)*8//maxv).ravel(),minlength=8)/1024).tolist())
 assert len(f)==168;return f
def train(X,y):
 X=np.asarray(X,float);y=np.asarray(y,int);assert set(y)=={0,1};m=X.mean(axis=0);s=np.maximum(X.std(axis=0),.02);x=np.clip((X-m)/s,-4,4);w=np.where(y==1,.5/sum(y==1),.5/sum(y==0))
 def loss(a):
    t=x@a[:-1]+a[-1];r=w*(expit(t)-y);return np.sum(w*(np.logaddexp(0,t)-y*t))+.05*np.dot(a[:-1],a[:-1]),np.r_[x.T@r+.1*a[:-1],r.sum()]
 obj=minimize(loss,np.zeros(x.shape[1]+1),jac=True,method='L-BFGS-B',options=dict(maxiter=500,gtol=1e-8,ftol=1e-12));assert obj.success and np.max(np.abs(loss(obj.x)[1]))<1e-4
 return m,s,obj.x,float(np.max(np.abs(loss(obj.x)[1])))
def predict(model,X):
 m,s,a,_=model;x=np.clip((np.asarray(X,float)-m)/s,-4,4);return (x@a[:-1]+a[-1]).tolist()
