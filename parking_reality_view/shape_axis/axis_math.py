import math,numpy as np
def unit(x):
    x=np.asarray(x,float);n=np.linalg.norm(x);return np.array([1.,0.]) if n<1e-12 else x/n
def shape_axis(xx,yy,xy):
    v=np.array([xx-yy,2*xy]);return unit(v),float(np.linalg.norm(v)/max(1e-12,xx+yy)),int(np.linalg.norm(v)<1e-12)
def pixels(m):
    y,x=np.nonzero(m)
    if not len(x):return shape_axis(0,0,0)
    a=x-x.mean();b=y-y.mean();return shape_axis((a*a).mean(),(b*b).mean(),(a*b).mean())
def polygon(points):
    p=np.asarray(points,float).reshape(-1,2);p=p-p.mean(0);q=np.roll(p,-1,axis=0);x,y=p.T;u,v=q.T;z=x*v-u*y;s=z.sum()
    if abs(s)<1e-8:return shape_axis(0,0,0)
    cx=((x+u)*z).sum()/(3*s);cy=((y+v)*z).sum()/(3*s)
    xx=((x*x+x*u+u*u)*z).sum()/(6*s)-cx*cx;yy=((y*y+y*v+v*v)*z).sum()/(6*s)-cy*cy
    xy=((2*x*y+x*v+u*y+2*u*v)*z).sum()/(12*s)-cx*cy;return shape_axis(xx,yy,xy)
def fit(groups):
    a=np.concatenate([x for x,y in groups]);b=np.concatenate([y for x,y in groups]);w=np.concatenate([np.full(len(x),1/(len(groups)*len(x))) for x,y in groups]);mu=w@a;sd=np.maximum(.05,np.sqrt(w@((a-mu)**2)));m=w@b;z=(a-mu)/sd;coef=np.linalg.solve(z.T@(w[:,None]*z)+.1*np.eye(z.shape[1]),z.T@(w[:,None]*(b-m)));return [i.tolist() for i in (mu,sd,m,coef)]
def infer(b,x,par):
    mu,sd,yi,coef=map(np.asarray,par);raw=(x-mu)/sd@coef+yi;G=np.array([unit(v) for v in raw]);c=(b[:,:2]+b[:,2:])/2;wh=np.maximum(1,b[:,2:]-b[:,:2]);L=[];nfallback=int(sum(np.linalg.norm(v)<1e-12 for v in raw))
    for i,t in enumerate(c):
        dist=np.linalg.norm(c-t,axis=1)/np.sqrt(np.prod(wh[i]));ds=[j for j in np.argsort(dist,kind='stable') if j!=i and dist[j]<=4][:6];nn=G[i] if not ds else np.average(G[ds],axis=0,weights=np.exp(-dist[ds]));v=(G[i]+nn)/2;nfallback+=int(np.linalg.norm(v)<1e-12);L.append(unit(v))
    B=np.column_stack((np.where(wh[:,0]>=wh[:,1],1.,-1.),np.zeros(len(b))));return {'B':B,'S':x[:,14:16],'G':G,'L':np.asarray(L)},nfallback
def angle(a,b):return np.degrees(np.arccos(np.clip(np.sum(np.asarray(a)*b,axis=-1),-1,1)))/2
