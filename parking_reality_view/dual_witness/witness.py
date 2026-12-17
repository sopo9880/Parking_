"""DW01 solver. No input camera identities, reference map, known matches or absolute time.

Points are row vectors, maps act by left multiplication on columns. A view's estimates
are in an arbitrary local gauge. Only pairs passing both gates may be used downstream.
"""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
import config_dw
from metric import fit, map_points
from rows import orientation
from motion import associate, groups

LIMIT=10


@dataclass
class Anchor:
    basis: np.ndarray
    still: np.ndarray


@dataclass
class Candidate:
    matrix: np.ndarray   # local plane a -> local plane b
    n: int
    strength: float
    residual: float


@dataclass
class Sync:
    lag: int
    hits: int
    span: int
    peak: float
    competitor: float
    pairs: int
    ok: bool


def warp(H,p):
    depth=p@H[2,:2]+H[2,2]
    if np.any(np.abs(depth)<1e-9):
        raise ValueError('mapping crosses horizon')
    return (p@H[:2,:2].T+H[:2,2])/depth[...,None]


def anchor(marks,t,p):
    H=fit(marks,'P')
    if H is None:
        return None
    base=orientation(map_points(H,marks))
    if base is None:
        return None
    B=np.eye(3)
    B[:2,:2]=base[1].T
    H=B@H
    z=map_points(H,p)
    active=[]
    for track in groups(associate(t,p)):
        if len(track)<45 or not np.isfinite(z[track]).all():
            continue
        q=z[track]
        center=np.median(q,axis=0)
        if np.quantile(np.linalg.norm(q-center,axis=1),.85)<.45:
            active.append(center)
    if len(active)<10:
        return None
    return Anchor(H,np.stack(active))


def movers(a,t,p):
    """Two-sided 0.8–1.6 second displacements; only genuinely sampled centre times."""
    if a is None:
        return np.empty((0,6))
    z=map_points(a.basis,p)
    rows=[np.empty((0,6))]
    for j,track in enumerate(groups(associate(t,p))):
        times=t[track]
        q=z[track]
        if len(track)<6 or not np.isfinite(q).all() or np.ptp(q,axis=0).max()<2.5:
            continue
        ix=np.arange(len(track))
        l=np.searchsorted(times,times-2,side='right')-1
        r=np.searchsorted(times,times+2)
        ii=ix[(l>=0)&(r<len(q))]
        left,right=l[ii],r[ii]
        u,v=q[ii]-q[left],q[right]-q[ii]
        d=u+v
        dist=np.linalg.norm(d,axis=1)
        speed=5*dist/(times[right]-times[left])
        good=(speed>=1.25)&(speed<13)&((times[right]-times[left])<=8)
        good&=(u*v).sum(1)>.7*np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
        rows.append(np.column_stack([times[ii],q[ii],d,np.full(len(ii),j)])[good])
    return np.concatenate(rows)


def votes(x,y):
    """Axial sign, residual rotation and scale votes; compact translation modes."""
    candidates=[]
    for sign in (1.,-1.):
        for scale in (.94,1.,1.06):
            for a in (-.06,0.,.06):
                r=sign*scale*np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
                shift=(y[:,None,:]-(x@r.T)[None,:,:]).reshape(-1,2)
                z=np.rint(shift/1.25).astype(int)
                bounds=np.ptp(z,axis=0)
                if bounds.max()>600:
                    continue
                offset=z.min(0)-2
                bins=np.zeros(tuple(bounds+5))
                np.add.at(bins,tuple((z-offset).T),1)
                blur=gaussian_filter(bins,.68,mode='constant')
                loc=np.argwhere((blur>=maximum_filter(blur,size=3))&(blur>=1.1))
                for c in loc[np.argsort(-blur[tuple(loc.T)],kind='stable')[:50]]:
                    v=(c+offset)*1.25
                    H=np.eye(3)
                    H[:2,:2]=r
                    H[:2,2]=v
                    candidates.append((blur[tuple(c)],H))
    # Retain only one near-duplicate per coarse shift and sign.
    seen={}
    for _,H in sorted(candidates,key=lambda q:-q[0]):
        key=(1 if H[0,0]>0 else -1,*np.rint(H[:2,2]/1.4).astype(int))
        if key not in seen:
            seen[key]=H
            yield H
        if len(seen)>=300:
            break


def calibrate(p,q,w):
    """Inhomogeneous DLT centered at support; projective term regularized toward zero."""
    x0,y0=p.mean(0),q.mean(0)
    u,v=p-x0,q-y0
    X=np.column_stack((u,np.ones(len(u))))
    Z=np.zeros(X.shape)
    B=np.block([[X,Z,-u*v[:,0,None]],[Z,X,-u*v[:,1,None]]])
    A=B*np.tile(w,2)[:,None]
    rhs=v.T.ravel()*np.tile(w,2)
    A=np.vstack((A,np.c_[np.zeros((2,6)),np.eye(2)*125]))
    rhs=np.r_[rhs,0.,0.]
    H=np.r_[np.linalg.lstsq(A,rhs,rcond=None)[0],1].reshape(3,3)
    if np.max(np.abs(u@H[2,:2]))>.24:
        return None
    H[:2]+=y0[:,None]*H[2]
    H[:,2]-=H[:,:2]@x0
    return H


def refine(x,y,H):
    """Reject unstable spans first. Then recover a small *relative* perspective term."""
    for tol in (1.65,1.42,1.18,.98,.86,.76,.69):
        D=cdist(warp(H,x),y)
        j=D.argmin(1)
        a=np.arange(len(x))
        i=a[(D.argmin(0)[j]==a)&(D[a,j]<=tol)]
        if len(i)<12:
            return None
        b=j[i]
        u=x[i]
        spread=np.linalg.svd(u-u.mean(0),compute_uv=False)[1]/np.sqrt(len(u))
        if spread<3.:
            return None
        residual=D[i,b]
        w=np.minimum(1.,(.44 if tol<1 else .75)/np.maximum(.01,residual))**.5
        if tol>1.20:
            pts=np.column_stack((u,np.ones(len(u))))
            H=np.eye(3)
            H[:2]=np.linalg.lstsq(pts*w[:,None],y[b]*w[:,None],rcond=None)[0].T
        else:
            H=calibrate(u,y[b],w)
            if H is None:
                return None
        S=H[:2,:2]-y[b].mean(0)[:,None]*H[2,:2]
        if np.linalg.det(S)<=0:
            return None
        sv=np.linalg.svd(S,compute_uv=False)
        if sv[0]>1.32 or sv[1]<.75 or sv[0]>sv[1]*1.27:
            return None
    err=np.linalg.norm(warp(H,u)-y[b],axis=1)
    # Penalize unmatched anchors only within the apparent common footprint.
    n=.5*((D.min(0)<5).sum()+(D.min(1)<5).sum())
    strength=float(np.exp(-.5*(err/.29)**2).sum()*(50/(n+16))**.78)
    return Candidate(H,len(i),strength,float(np.median(err)))


def propose(a,b):
    if a is None or b is None:
        return None
    best=None
    for initial in votes(a.still,b.still):
        c=refine(a.still,b.still,initial)
        if c is not None and (best is None or c.strength>best.strength):
            best=c
    # Challenge row aliases by one and two pitches around the strongest basin.
    # Magnitudes are in the unsigned local gauge, not a manually entered layout.
    if best is not None:
        origin=best.matrix
        for pitch in (-5.3,-2.65,2.65,5.3):
            adjusted=origin.copy()
            adjusted[0]+=adjusted[2]*pitch
            c=refine(a.still,b.still,adjusted)
            if c is not None and c.strength>best.strength:
                best=c
    if best and best.strength>=7.5:
        return best
    return None


def normal(v):
    return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)


def clock(c,a,b):
    """Support is limited to one directed match per tick per lag; no track-pair labels."""
    zero=Sync(0,0,0,0.,0.,0,False)
    if c is None or not len(a) or not len(b):
        return zero
    A=warp(c.matrix,a[:,1:3])
    B=b[:,1:3]
    U=normal(warp(c.matrix,a[:,1:3]+a[:,3:5])-A)
    V=normal(b[:,3:5])
    ka=cKDTree(np.c_[A,a[:,0]*.06])
    kb=cKDTree(np.c_[B,b[:,0]*.06])
    edge=ka.sparse_distance_matrix(kb,1.65,output_type='ndarray')
    i,j=edge['i'],edge['j']
    radius=np.linalg.norm(A[i]-B[j],axis=1)
    lag=(b[j,0]-a[i,0]).astype(int)
    keep=(np.abs(lag)<=LIMIT)&(radius<=1.15)&((U[i]*V[j]).sum(1)>=.85)
    if not keep.any():
        return zero
    i,j,lag,radius=i[keep],j[keep],lag[keep],radius[keep]
    score=np.exp(-.5*(radius/.45)**2)
    # One representative per (lag,time), even when several movers travel together.
    loc=np.lexsort((-score,a[i,0],lag))
    cell=np.c_[lag,a[i,0]][loc]
    take=loc[np.r_[True,(np.diff(cell,axis=0)!=0).any(1)]]
    mass=np.bincount(lag[take]+LIMIT,weights=score[take],minlength=2*LIMIT+1)
    peak=int(mass.argmax())
    peer=float(mass[np.abs(np.arange(len(mass))-peak)>1].max())
    ok=take[(lag[take]==peak-LIMIT)&(radius[take]<=.85)]
    span=int(np.ptp(a[i[ok],0])) if len(ok) else 0
    pairs=len(np.unique(np.c_[a[i[ok],5],b[j[ok],5]],axis=0))
    accept=(len(ok)>=10 and span>=12 and mass[peak]>=12. and mass[peak]>1.4*peer)
    return Sync(peak-LIMIT,len(ok),span,float(mass[peak]),peer,pairs,bool(accept))


def raster(a,b,c):
    if c is None:
        return None
    return np.linalg.solve(b.basis,c.matrix@a.basis)
