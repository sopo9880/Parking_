import cv2,numpy as np
from burst_base import grid,predict
D=sorted([(x,y) for x in range(-2,3) for y in range(-2,3)],key=lambda v:(abs(v[0])+abs(v[1]),v[0],v[1]))
def shift(im,dx,dy):
 mat=np.array([[1,0,dx],[0,1,dy]],np.float64);return cv2.warpAffine(im,mat,im.shape[::-1],flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_REFLECT101)
def objective(a,b,audit=False):
 def lo(q):return cv2.GaussianBlur(q.astype(np.float32),(0,0),1)
 zz=[]
 for x,y in zip(grid(lo(a)),grid(lo(b))):
    h,w=x.shape;xs=x[7:h-7:3,7:w-7:3];v=[]
    for dx,dy in D:
        ys=y[7+dy:h-7+dy:3,7+dx:w-7+dx:3];v.append(float(np.minimum(np.abs(xs-ys),20).mean(dtype=np.float64)))
        if audit:
            yy,xx=np.mgrid[7:h-7:3,7:w-7:3];val=np.clip(abs(x[yy,xx].astype(float)-y[yy+dy,xx+dx].astype(float)),0,20).sum()/xx.size;assert abs(val-v[-1])<1e-6
    zz.append(v)
 return np.asarray(zz)
def decide(z):
 ii=np.argmin(z,1);best=z[np.arange(4),ii];second=np.partition(z,1,axis=1)[:,1];v=D[ii[0]] if len(set(ii))==1 and np.all(second-best>.02*best) else None;return dict(Z=(0,0),P=D[int(np.argmin(z.mean(0)))],V=v)
def inputs(x,side,d,seed):
 cut=x.shape[1]//2;b=x.copy();sl=slice(cut,None) if side else slice(None,cut);b[:,sl]=cv2.GaussianBlur(x,(0,0),4.)[:,sl];rg=np.random.default_rng(seed);n1=rg.normal(0,8,x.shape);n2=rg.normal(0,8,x.shape);rnd=lambda v,n:np.clip(np.rint(v.astype(float)+n),0,255).astype(np.uint8);g=shift(b,*d);l=g.copy();l[:,:cut]=shift(b,1,0)[:,:cut];l[:,cut:]=shift(b,-1,0)[:,cut:];a=rnd(b,n1);return {k:(a,rnd(y,n2)) for k,y in [('I',b),('G',g),('L',l)]}

