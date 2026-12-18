"""Always an 'unknown' mask: abstained cells are not zero cars."""
import numpy as np,cv2
from collections import deque
R,C=9,16
def grid(b,shape):
    h,w=shape;a=np.asarray(b,float).reshape(-1,4);xy=(a[:,:2]+a[:,2:])*.5
    ix=np.floor(xy[:,0]*C/w).astype(int).clip(0,C-1);iy=np.floor(xy[:,1]*R/h).astype(int).clip(0,R-1)
    return np.bincount(iy*C+ix,minlength=R*C).reshape(R,C)
def motion(a,b):
    h,w=a.shape;assert h%R==0
    flow=cv2.calcOpticalFlowFarneback(a,b,None,.5,3,15,3,5,1.2,0);mag=np.linalg.norm(flow,axis=2)
    return np.array([[np.quantile(mag[y*h//R:(y+1)*h//R,x*w//C:(x+1)*w//C],.9) for x in range(C)] for y in range(R)])
def grow(a):return cv2.dilate(a.astype(float),np.ones((3,3),np.uint8))
def hold(a,tie):
    ids=np.lexsort((tie,-np.asarray(a,float).ravel()))[:36];z=np.zeros(R*C,bool);z[ids]=True;return z.reshape(R,C)
class State:
    def __init__(self):self.d=deque(maxlen=4);self.f=deque(maxlen=4);self.pre=None;self.last=None
    def step(self,gray,cnt,alarm,tie):
        off=np.zeros((R,C),bool);res={k:off.copy() for k in 'KZUDF'}
        if not alarm and self.pre is not None:
            self.d.append(grow(np.abs(cnt-self.last)));self.f.append(grow(motion(self.pre,gray)))
        if alarm:
            res['Z'][:]=True;res['U']=hold(off,tie);res['D']=hold(np.max(self.d,axis=0) if self.d else off,tie);res['F']=hold(np.max(self.f,axis=0) if self.f else off,tie)
        self.pre=gray;self.last=cnt;return res
