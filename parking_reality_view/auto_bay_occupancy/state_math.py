import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
def score_h(pts,b):
    p=np.asarray(pts,float).reshape(-1,2);b=np.asarray(b,float).reshape(-1,4)
    if not len(b):return np.zeros(len(p))
    d=(p[:,None,:]-(b[None,:,:2]+b[None,:,2:])/2)/np.maximum(.05,b[None,:,2:]-b[None,:,:2])
    return np.exp(-2*np.min(np.sum(d*d,axis=2),axis=1))
def bilinear(img,p):
    a=np.asarray(p,float).reshape(-1,2).clip([0,0],[img.shape[1]-1,img.shape[0]-1]);i=np.floor(a).astype(int);j=np.minimum(i+1,[img.shape[1]-1,img.shape[0]-1]);dx=(a[:,0]-i[:,0])[:,None];dy=(a[:,1]-i[:,1])[:,None]
    return (1-dy)*((1-dx)*img[i[:,1],i[:,0]]+dx*img[i[:,1],j[:,0]])+dy*((1-dx)*img[j[:,1],i[:,0]]+dx*img[j[:,1],j[:,0]])
def train(x,y,w):
    x=np.asarray(x,float);y=np.asarray(y,float);w=np.asarray(w,float)/sum(w);mu=w@x;sd=np.maximum(.02,np.sqrt(w@((x-mu)**2)));z=(x-mu)/sd
    def obj(b):
        s=z@b[:-1]+b[-1];e=w*(expit(s)-y)
        return w@(np.logaddexp(0,s)-y*s)+.05*(b[:-1]@b[:-1]),np.r_[z.T@e+.1*b[:-1],e.sum()]
    sol=minimize(obj,np.zeros(z.shape[1]+1),jac=True,method='L-BFGS-B',options={'maxiter':400,'ftol':1e-11})
    if not sol.success:raise ValueError(sol.message)
    return mu,sd,sol.x
def pred(x,fit):
    mu,sd,b=fit;return expit(((x-mu)/sd)@b[:-1]+b[-1])
def devf(y,h):
    vals=[]
    for c in (0,1):
        n=(y==c).sum()+(h==c).sum();vals.append(2*((y==c)&(h==c)).sum()/n if n else 0)
    return sum(vals)/2
def classify(s,cut):
    a={k:(v>=cut[k]).astype(int) for k,v in s.items()};a['B']=np.ones_like(a['H']);a['A']=np.where(a['H']==a['M'],a['H'],-1);return a

