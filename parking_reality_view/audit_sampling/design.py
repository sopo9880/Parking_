"""Finite-population audit, with no feedback to the detector."""
import hashlib,math
import numpy as np
K=18
def rank(risk,group):
    return sorted(range(len(risk)),key=lambda i:(risk[i],hashlib.sha256(f'FAS01|{group}|{i}'.encode()).digest()))
def groups(rank,arm):
    n=len(rank)
    if arm=='U':return [(rank,K)]
    cut=(0,n//3,2*n//3,n);alloc=(6,6,6) if arm=='E' else (3,6,9)
    return [(rank[a:b],k) for a,b,k in zip(cut,cut[1:],alloc)]
def systematic(n,q):
    assert n>=K;return [(q+j*n//K)%n for j in range(K)]
def estimates(y,r,arm,seed,reps=5000):
    z=np.array(y,dtype=float);N=len(y);mean=z.mean(axis=0);rng=np.random.default_rng(seed);den=N
    if arm=='T':
        ys=z[r[-K:]].mean(axis=0);b=ys-mean;v=np.zeros(z.shape[1]);mc=np.broadcast_to(ys,(reps,len(mean)))
    elif arm=='S':
        rr=np.array([systematic(N,i) for i in range(N)]);assert np.all(np.bincount(rr.flatten(),minlength=N)==K) and all(len(set(t))==K for t in rr);allv=z[rr].mean(axis=1);b=allv.mean(axis=0)-mean;v=allv.var(axis=0);mc=allv[rng.integers(N,size=reps)]
    else:
        gs=groups(r,arm);assert sum(k for g,k in gs)==K;v=np.zeros_like(mean);m=np.zeros_like(mean);pi=np.zeros(N);pi2=np.zeros((N,N));coef=np.zeros(N);mc=np.zeros((reps,len(mean)))
        for ix,k in gs:
            m0=len(ix);assert m0>=k and m0>=2;w=m0/N;v+=w*w*(1-k/m0)*z[ix].var(axis=0,ddof=1)/k;m+=w*z[ix].mean(axis=0);pi[ix]=k/m0;coef[ix]=w/k
            picks=np.argpartition(rng.random((reps,m0)),k-1,axis=1)[:,:k];mc+=w*z[np.asarray(ix)[picks]].mean(axis=1)
        pi2[:,:]=np.outer(pi,pi)
        for ix,k in gs:
            h=len(ix);pi2[np.ix_(ix,ix)]=k*(k-1)/(h*(h-1))
        np.fill_diagonal(pi2,pi);cov=pi2-np.outer(pi,pi);ycoef=z*coef[:,None];other=np.einsum('ix,ij,jx->x',ycoef,cov,ycoef);assert np.allclose(other,v,atol=1e-11,rtol=1e-9)
        assert np.allclose((ycoef*pi[:,None]).sum(axis=0),mean,atol=1e-12);b=m-mean
    result={}
    for j,name in enumerate(('Y','H')):
        rmse=float(np.sqrt(v[j]+b[j]**2));result[name]=dict(bias=float(b[j]),var=float(v[j]),rmse=rmse,mc_rmse=float(np.sqrt(((mc[:,j]-mean[j])**2).mean())),mean=float(mean[j]))
    return result

