import numpy as np
def center(poly):
    p=np.asarray(poly,np.float64);q=np.roll(p,-1,axis=0);z=p[:,0]*q[:,1]-q[:,0]*p[:,1];s=z.sum()
    if abs(s)<1e-7:raise ValueError('degenerate')
    return ((p+q)*z[:,None]).sum(0)/(3*s),abs(s)/2
def features(box,patch):
    x,y,r,b=box;w=max(r-x,1);h=max(b-y,1);ox,oy,mask=patch;v,u=np.nonzero(mask)
    if not len(u):return np.array([np.log(w/h),0]+[0.]*12)
    u=(u+ox+.5-x)/w;v=(v+oy+.5-y)/h
    return np.array([np.log(w/h),len(u)/(w*h),u.mean(),v.mean(),u.std(),v.std(),((u-u.mean())*(v-v.mean())).mean(),u.max()-u.min(),v.max()-v.min(),*np.quantile(u,[.25,.75]),*np.quantile(v,[.25,.75]),np.mean(v>.5)])
def train(X,Y):
    x=np.asarray(X);y=np.asarray(Y);mx=x.mean(0);sx=np.maximum(x.std(0),.05);my=y.mean(0);z=(x-mx)/sx
    coef=np.linalg.solve(z.T@z+len(z)*.1*np.eye(z.shape[1]),z.T@(y-my))
    return dict(mx=mx.tolist(),sx=sx.tolist(),my=my.tolist(),coef=coef.tolist(),n=len(x))
def positions(box,feat,fit):
    a=np.asarray(box);wh=a[2:]-a[:2];v=(feat-fit['mx'])/fit['sx'];m=v@np.asarray(fit['coef'])+fit['my']
    return {k:a[:2]+wh*np.clip(x,-.5,1.5) for k,x in {'C':[.5,.5],'F':[.5,.9],'K':fit['my'],'M':m}.items()}
def inside(pt,poly):
    # Ray parity with inclusive edges. Operate at float32-quantized coordinates, like OpenCV.
    x,y=map(float,np.asarray(pt,np.float32));p=np.asarray(poly,np.float32).astype(float);q=np.roll(p,-1,axis=0)
    dx,dy=(q-p).T;cross=(x-p[:,0])*dy-(y-p[:,1])*dx
    at=(np.abs(cross)<1e-7)&(x>=np.minimum(p[:,0],q[:,0])-1e-9)&(x<=np.maximum(p[:,0],q[:,0])+1e-9)&(y>=np.minimum(p[:,1],q[:,1])-1e-9)&(y<=np.maximum(p[:,1],q[:,1])+1e-9)
    if at.any():return True
    v=(p[:,1]>y)!=(q[:,1]>y);r=p[v,0]+(y-p[v,1])*dx[v]/dy[v];return bool(np.sum(x<r)%2)

