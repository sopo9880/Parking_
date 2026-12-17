"""Anonymous centre stream -> finite, unoriented through-traffic support.

No parking targets, map annotations, source coordinates, camera labels, actual headings
or identity enter this module. Coordinates after rectification are *estimates*.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
import config_at
from metric import fit, map_points
from motion import associate, groups

RADIUS=2.0


def links(t,p):
    """Re-use the causal anonymous linker, not a true ID sequence."""
    result=associate(t,p)
    return [r for r in groups(result) if len(r)>=4]


def slices(t,p):
    """K uses a short displacement. T needs continued motion on BOTH sides.

    The 5 Hz input can have up to three missing ticks, never longer bridges.
    No support is emitted at an interpolated-only time.
    """
    empty=np.empty((0,2))
    if len(t)<4 or np.ptp(p,axis=0).max()<.45:
        return empty,empty,empty
    ix=t-t[0]
    if (np.diff(ix)<=0).any() or (np.diff(ix)>4).any():
        raise ValueError('link continuity')
    grid=np.arange(ix[-1]+1)
    q=np.column_stack([np.interp(grid,ix,d) for d in p.T])
    q=gaussian_filter1d(q,1.,axis=0,mode='nearest')
    # One-sided near the boundary, symmetric elsewhere. Same local evidence for K and T.
    a=np.maximum(0,ix-2)
    b=np.minimum(ix+2,ix[-1])
    step=q[b]-q[a]
    speed=np.linalg.norm(step,axis=1)*5/(b-a)
    active=(speed>=.95)&(speed<=13.)
    moving=q[ix[active]]
    if len(moving)<3 or np.ptp(moving,axis=0).max()<5:
        return moving,empty,empty
    length=np.linalg.norm(np.diff(q,axis=0),axis=1)
    arc=np.r_[0.,np.cumsum(length)]
    i=ix[active]
    lo=np.searchsorted(arc,arc[i]-4.6,side='right')-1
    hi=np.searchsorted(arc,arc[i]+4.6)
    ok=(lo>=0)&(hi<len(arc))&(i-lo<=18)&(hi-i<=18)
    i,lo,hi=i[ok],lo[ok],hi[ok]
    if not len(i):
        return moving,empty,empty
    u,v=q[i]-q[lo],q[hi]-q[i]
    product=(u*v).sum(1)
    l,r=np.linalg.norm(u,axis=1),np.linalg.norm(v,axis=1)
    discontinuity=np.r_[0,np.cumsum(length>2.6)]
    ok=(product>=.88*l*r)&(l>=.92*(arc[i]-arc[lo]))&(r>=.92*(arc[hi]-arc[i]))
    ok&=discontinuity[hi]==discontinuity[lo]
    # Four real observations on either side, including the central one.
    ok&=np.searchsorted(ix,i,side='right')-np.searchsorted(ix,lo)>=4
    ok&=np.searchsorted(ix,hi,side='right')-np.searchsorted(ix,i)>=4
    tangent=(u+v)[ok]
    return moving,q[i[ok]],tangent/np.linalg.norm(tangent,axis=1,keepdims=True)


def medians(points,directions,ids):
    """Fill between opposing, nearly parallel passes supported on both sides."""
    if len(points)<2:
        return np.empty((0,2))
    edges=cKDTree(points).query_pairs(5.4,output_type='ndarray')
    a,b=edges.T
    pair=(ids[a]!=ids[b])&((directions[a]*directions[b]).sum(1)<-.96)
    a,b=a[pair],b[pair]
    d=points[a]-points[b]
    valid=(np.linalg.norm(d,axis=1)>=2.2)
    for e in (a,b):
        valid&=np.abs((directions[e]*d).sum(1))<=.75
    return (points[a[valid]]+points[b[valid]])/2


def trace(H,t,p,chains,seconds):
    """Return all four local supports. A lack of support means unknown."""
    empty=np.empty((0,2))
    if H is None:
        return {k:empty for k in config_at.METHODS}
    cut=int(np.searchsorted(t,5*seconds))
    z=map_points(H,p[:cut])
    moving,through,dirs=[empty],[empty],[empty]
    ids=[np.empty(0,np.int32)]
    for j,chain in enumerate(chains):
        take=chain[chain<cut]
        if len(take)<4:
            continue
        xy=z[take]
        if not np.isfinite(xy).all():
            continue
        k,u,d=slices(t[take],xy)
        moving.append(k)
        through.append(u)
        dirs.append(d)
        ids.append(np.full(len(u),j,np.int32))
    K=np.concatenate(moving)
    T=np.concatenate(through)
    axes=np.concatenate(dirs)
    extra=medians(T,axes,np.concatenate(ids))
    J=T+5*np.column_stack((-axes[:,1],axes[:,0]))
    return dict(K=K,T=T,D=np.vstack((T,extra)),J=J)


def cover(support,queries):
    """Closed union of 2-unit disks in the estimated local plane."""
    out=np.zeros(len(queries),bool)
    good=np.isfinite(queries).all(1)
    if len(support) and good.any():
        out[good]=cKDTree(support).query(queries[good],k=1)[0]<=RADIUS
    return out
