"""MS01: single-view, image-plane, offline direction estimation at 5 observations/s.

No knowledge of source, site, space markings, view, vehicle class, heading,
camera matrices or identity. Track numbers have a meaning only within this call.
"""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist

METHODS = ("F","C","T","A","U","M","T8","TM")
WINDOWS = ("W0","W2","W8")
ABSENT, STILL, FORWARD, REVERSE, UNSURE = -2, 0, 1, -1, 2


def associate(t,xy):
    """Causal T-by-T, reciprocal nearest neighbours; cap gap at 3 missing ticks."""
    n=len(t)
    if t.shape!=(n,) or xy.shape!=(n,2) or np.any(np.diff(t)<0) or not np.isfinite(xy).all():
        raise ValueError("expected sorted time and finite xy")
    track=np.full(n,-1,np.int32)
    if not n:
        return track
    center=np.empty((n,2))
    velocity=np.zeros_like(center)
    support=np.zeros(n,np.int32)
    last=np.empty(n,np.int32)
    live=np.empty(0,np.int32)
    starts=np.r_[0,1+np.flatnonzero(np.diff(t)),n]
    created=0
    for a,b in zip(starts[:-1],starts[1:]):
        step=t[a]
        live=live[step-last[live]<=4]
        points=xy[a:b]
        ids=track[a:b]
        if len(live):
            gap=step-last[live]
            pred=center[live]+(.82**(gap-1)*gap)[:,None]*velocity[live]
            cost=cdist(pred,points)
            speed=np.linalg.norm(velocity[live],axis=1)
            limit=np.where(support[live]<2,19.,4.8+speed*.65)+1.4*(gap-1)
            cost[cost>limit[:,None]]=np.inf
            cost+=.55*(gap-1)[:,None]
            for _ in range(4):
                c=np.argmin(cost,axis=1)
                r=np.argmin(cost,axis=0)
                rr=np.flatnonzero((np.arange(len(live))==r[c]) & np.isfinite(cost[np.arange(len(live)),c]))
                if not len(rr):
                    break
                cc=c[rr]
                it=live[rr]
                ids[cc]=it
                v=(points[cc]-center[it])/gap[rr,None]
                w=np.where(support[it]==1,1.,.62)[:,None]
                velocity[it]=w*v+(1-w)*velocity[it]
                cost[rr,:]=np.inf
                cost[:,cc]=np.inf
                if np.all(ids>=0):
                    break
        missing=ids<0
        births=np.arange(created,created+int(missing.sum()),dtype=np.int32)
        ids[missing]=births
        if len(births):
            live=np.r_[live,births]
        created+=len(births)
        center[ids]=points
        last[ids]=step
        support[ids]+=1
    return track


def groups(k):
    if not len(k):
        return
    order=np.argsort(k,kind="stable")
    yield from np.split(order,np.flatnonzero(np.diff(k[order]))+1)


def unit(v):
    return v/max(float(np.linalg.norm(v)),1e-9)


@dataclass(frozen=True)
class Options:
    blur: float=2.0
    min_pixel: float=.35
    noise_factor: float=.65
    margin: float=.35
    anchor: float=1.55
    coupling: float=4.4
    heading_window: int=5


def differences(t,p,cfg):
    times=t-t[0]
    j=np.arange(int(times[-1])+1)
    x=np.stack([np.interp(j,times,q) for q in p.T],axis=1)
    noise=float(np.median(np.abs(np.diff(x,n=2,axis=0))))/.94
    threshold=max(cfg.min_pixel,cfg.noise_factor*noise)
    v=gaussian_filter1d(x,cfg.blur,order=1,axis=0,mode="nearest")[times]
    speed=np.linalg.norm(v,axis=1)
    # The first/last 0.4 s can still contribute, but gaps do not produce outputs.
    active=speed>=threshold
    return v,speed,active,threshold


def votes(gain,edges):
    """Forced-state margin via binary max-sum on a path; states ±1."""
    out=np.empty(len(gain))
    left=0.
    for j,bias in enumerate(gain):
        out[j]=bias+left
        if j<len(edges):
            a=edges[j]
            left=.5*(abs(out[j]+a)-abs(out[j]-a))
    right=0.
    for j in range(len(gain)-1,-1,-1):
        out[j]+=right
        if j:
            a=edges[j-1]
            z=gain[j]+right
            right=.5*(abs(z+a)-abs(z-a))
    return out


def resolve(t,v,speed,threshold,cfg):
    """Infer travel sign on contiguous moving bouts, not points of a parked car."""
    unitv=v/speed[:,None]
    cosine=np.sum(unitv[1:]*unitv[:-1],axis=1)
    parts=np.split(np.arange(len(t)),1+np.flatnonzero((np.diff(t)>2)|(cosine<.15)))
    sizes=[len(part) for part in parts]
    starts,ends,gain=[],[],[]
    for part in parts:
        w=cfg.heading_window
        starts.append(unit(v[part[:w]].sum(axis=0)))
        ends.append(unit(v[part[-w:]].sum(axis=0)))
        window=min(5,len(part))
        peak=float(np.convolve(speed[part],np.ones(window)/window,"valid").max())
        mass=min(1.,len(part)/5)
        # Strong sustained displacement is a forward cue, not a proof of gear.
        gain.append(mass*min(6.,.025+(peak/cfg.anchor)**2))
    edges=[]
    for j,(a,b) in enumerate(zip(parts,parts[1:])):
        gap=t[b[0]]-t[a[-1]]
        bridge=min(1.,np.sqrt(min(sizes[j],sizes[j+1])/3))
        edges.append(cfg.coupling*float(ends[j]@starts[j+1])*bridge/(1+(gap/55)**2))
    margin=np.repeat(votes(gain,edges),sizes)
    ablated=np.repeat(votes([gain[0]]+[0.]*(len(parts)-1),edges),sizes)
    return margin,ablated


def signs(t,p,cfg=Options()):
    """Columns F=assume forward, C=chord, T=adjacent, A=first, U=no abstention, M=full."""
    pred=np.full((len(t),len(METHODS)),STILL,dtype=np.int8)
    if len(t)<5 or np.linalg.norm(np.ptp(p,axis=0))<3.:
        return pred
    v,speed,active,threshold=differences(t,p,cfg)
    j=np.flatnonzero(active)
    if not len(j):
        return pred
    d=v[j]
    chord=np.median(p[-3:],axis=0)-np.median(p[:3],axis=0)
    flips=np.sum(d[:-1]*d[1:],axis=1)<0
    chain=1-2*(np.r_[0,np.cumsum(flips)]%2)
    chain*=chain[np.argmax(speed[j])]
    m,f=resolve(t[j],d,speed[j],threshold,cfg)
    pred[j,0]=FORWARD
    pred[j,1]=np.where(d@chord<0,REVERSE,FORWARD)
    pred[j,2]=chain
    pred[j,3]=np.where(f<0,REVERSE,FORWARD)
    pred[j,4]=np.where(m<0,REVERSE,FORWARD)
    pred[j,5]=np.where(np.abs(m)<cfg.margin,UNSURE,pred[j,4])
    pred[j,6]=chain if np.linalg.norm(np.ptp(p,axis=0))>=8 else UNSURE
    pred[j,7]=np.where(np.abs(m)<cfg.margin,UNSURE,chain)
    return pred


def infer(t,p,oracle=None,cfg=Options()):
    tracks=associate(t,p) if oracle is None else np.asarray(oracle,dtype=np.int32)
    y=np.zeros((len(t),len(METHODS)),np.int8)
    for group in groups(tracks):
        y[group]=signs(t[group],p[group],cfg)
    return tracks,y


def windows(t,xy,tr,cfg=Options()):
    """Read two-second batches; same 20 s of prior centers with 0/2/8 s of lookahead."""
    out=np.zeros((len(t),len(WINDOWS)),np.int8)
    for ix in groups(tr):
        a,p=t[ix],xy[ix]
        # Safe early exit: no subset can exceed the full range in any dimension.
        if len(a)<5 or np.linalg.norm(np.ptp(p,axis=0))<3.:
            continue
        for b in np.unique(a//10):
            start=b*10
            lo,left,right=a.searchsorted([start-100,start,start+10])
            for k,lag in enumerate([0,10,40]):
                end=a.searchsorted(start+10+lag)
                block=signs(a[lo:end],p[lo:end],cfg)
                out[ix[left:right],k]=block[left-lo:right-lo,METHODS.index("M")]
    return out
