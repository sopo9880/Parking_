"""DHM01 fixed uncalibrated screen grid and ridge estimators. No camera coordinate input."""
import numpy as np
R,C=9,16
def valid(shape,zone):
    h,w=shape;Y,X=np.indices((R,C))
    if zone is None:return np.ones((R,C),bool)
    a,b,dx,dy=zone
    return (X*w/C>=a)&(Y*h/R>=b)&((X+1)*w/C<=a+dx)&((Y+1)*h/R<=b+dy)
def values(box,shape):
    h,w=shape;b=np.asarray(box,float).reshape(-1,4);xy=(b[:,:2]+b[:,2:])*.5
    xy=xy[(xy[:,0]>=0)&(xy[:,0]<=w)&(xy[:,1]>=0)&(xy[:,1]<=h)]
    ix=np.minimum(C-1,(xy[:,0]*C/w).astype(int));iy=np.minimum(R-1,(xy[:,1]*R/h).astype(int))
    counts=np.bincount(iy*C+ix,minlength=R*C).reshape(R,C);return counts,xy
def hist(xy,shape):
    h,w=shape;x=np.asarray(xy,float).reshape(-1,2)
    return np.histogram2d(x[:,1],x[:,0],bins=(R,C),range=((0,h),(0,w)))[0]
def fit(x,y,alpha=.1):
    x=np.asarray(x,np.float64);y=np.asarray(y,np.float64);mu=x.mean(0);std=np.maximum(x.std(0),.01);z=(x-mu)/std;m=y.mean()
    reg=z.T@z+len(z)*alpha*np.eye(z.shape[1]);w=np.linalg.solve(reg,z.T@(y-m))
    return mu,std,m,w
def pred(x,fit):
    mu,std,m,w=fit;return np.maximum(0,((x-mu)/std)@w+m)
def prior(total,count):
    n=np.asarray(count);return np.divide(total,n,out=np.full(n.shape,np.sum(total)/n.sum(),float),where=n>0)
