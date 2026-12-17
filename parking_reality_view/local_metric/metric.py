"""Estimate a plane metric from unsigned vehicle contact quadrilaterals.

No location IDs, correspondence, lane labels, reference camera or moving target
trajectories are accepted by the fit. Returned coordinates may be reflected,
rotated or translated without changing any distance.
"""
import numpy as np
from scipy.optimize import least_squares

CAR=(4.7,2.0)
MIN_MARKS=12
MODES=("S","A","P")


def map_points(H,points):
    xy=np.asarray(points,dtype=np.float64)
    if H is None:
        return np.full_like(xy,np.nan)
    h=np.asarray(H,float)
    if h.shape!=(3,3) or xy.shape[-1]!=2:
        raise ValueError("shape")
    z=xy[...,0]*h[2,0]+xy[...,1]*h[2,1]+h[2,2]
    num=xy@h[:2,:2].T+h[:2,2]
    return np.divide(num,z[...,None],out=np.full_like(num,np.nan),
                     where=(z[...,None]>.12))


def edges(q):
    long=(q[...,1,:]-q[...,0,:]+q[...,2,:]-q[...,3,:])/2
    short=(q[...,3,:]-q[...,0,:]+q[...,2,:]-q[...,1,:])/2
    return long,short


def unsigned_area(q):
    x,y=edges(q)
    return np.abs(x[...,0]*y[...,1]-x[...,1]*y[...,0])


def fit(marks,mode="P"):
    """Points must occur in cyclic order with a putative long side first."""
    if mode not in MODES:
        raise ValueError("unknown mode")
    marks=np.asarray(marks,float)
    if marks.ndim!=3 or marks.shape[1:]!=(4,2) or not np.isfinite(marks).all():
        raise ValueError("expected finite n×4×2")
    marks=marks[unsigned_area(marks)>1e-6]
    if len(marks)<MIN_MARKS:
        return None
    centers=marks.mean(1)
    origin=np.median(centers,axis=0)
    values=np.linalg.svd(centers-centers.mean(0),compute_uv=False)
    if values[0]<1e-8 or values[-1]<.035*values[0]:
        return None
    rad=float(np.max(np.linalg.norm(marks-origin,axis=2)))
    base=np.sqrt(np.prod(CAR)/np.median(unsigned_area(marks)))
    if not .0001<base<1000 or rad<1e-7:
        return None
    def matrix(v):
        a,b,c=v[:3]
        p=np.asarray(v[3:])/rad if len(v)==5 else np.zeros(2)
        r=base*np.array([[np.exp(a),c],[0,np.exp(b)]])
        h=np.eye(3)
        h[:2,:2]=r
        h[:2,2]=-r@origin
        h[2,:2]=p
        h[2,2]=1-p@origin
        return h

    def residual(v):
        q=map_points(matrix(v),marks)
        x,y=edges(q)
        a=np.maximum(np.linalg.norm(x,axis=1),1e-9)
        b=np.maximum(np.linalg.norm(y,axis=1),1e-9)
        return np.concatenate((np.log(a/CAR[0]),np.log(b/CAR[1]),
                               .65*np.sum(x*y,axis=1)/(a*b)))

    if mode=="S":
        return matrix(np.zeros(3))
    size=3 if mode=="A" else 5
    limits=np.array([1.7,1.7,3.,.55,.55])[:size]
    fit=least_squares(residual,np.zeros(size),bounds=(-limits,limits),
                      loss="soft_l1",f_scale=.11,max_nfev=80)
    if not fit.success or np.median(np.abs(fit.fun))>.65:
        return None
    return matrix(fit.x)


def displace(marks):
    """Deterministic negative control: retain geometry, reassign locations."""
    center=marks.mean(1,keepdims=True)
    return marks-center+np.random.default_rng(1128921).permutation(center)
