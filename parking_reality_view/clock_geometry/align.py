"""Anonymous ground-contact proposals, time-ordered splits and bidirectional transfer.
All coordinates are divided by the IMAGE WIDTH in both axes. No fit function takes an identity.
"""
from dataclasses import dataclass
import numpy as np
import cv2 as cv
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

TOL=.025
HEIGHT=9/16
EMPTY=np.empty((0,2))


def xy(p):
    a=np.asarray(p,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=2 or not np.isfinite(a).all():
        raise ValueError('Coordinates only, no identity or appearance fields')
    return a


def project(points,H):
    p=xy(points)
    u=p@H[:2,:2].T+H[:2,2]
    v=p@H[2,:2]+H[2,2]
    return np.divide(u,v[:,None],out=np.full_like(u,1.e4),where=(abs(v[:,None])>1.e-9))


def valid(H):
    return H is not None and H.shape==(3,3) and np.isfinite(H).all() and np.linalg.cond(H)<1.e8


def hull(p):
    return cv.convexHull(np.float32(p)).reshape(-1,2) if len(p)>0 else EMPTY.copy()


def area(points):
    return abs(cv.contourArea(np.float32(hull(points))))/HEIGHT if len(points)>=3 else 0.


def inside(polygon,points):
    if len(polygon)<3:return np.zeros(len(points),bool)
    x=np.float32(polygon)
    return np.array([cv.pointPolygonTest(x,(float(a),float(b)),False)>=0 for a,b in points],bool)


def errors(a,b,H):
    da=project(a,H)-b
    db=project(b,np.linalg.inv(H))-a
    return np.maximum(np.linalg.norm(da,axis=1),np.linalg.norm(db,axis=1))


def weights(distance):
    return np.maximum(0.,1-(distance/TOL)**2)


def one_to_one(q):
    if q.ndim!=2:raise ValueError('Cost table required')
    if not q.size or not np.any(q>0):
        return np.empty(0,int),np.empty(0,int)
    r,c=linear_sum_assignment(-q)
    ok=q[r,c]>0
    return r[ok],c[ok]


def link(a,b,H):
    if not len(a) or not len(b) or not valid(H):
        return np.empty(0,int),np.empty(0,int)
    p=project(a,H)
    q=project(b,np.linalg.inv(H))
    d=np.maximum(np.linalg.norm(p[:,None]-b,axis=2),np.linalg.norm(a[:,None]-q,axis=2))
    return one_to_one(weights(d))


def grid(frame_count,fps):
    return np.arange(round(3*fps),frame_count-round(2*fps),dtype=int)


@dataclass
class SetSeries:
    points: np.ndarray
    ticks: np.ndarray
    indices: list
    features: np.ndarray


def prepare(seq,fps):
    # At each observation, describe only the recurrence of its location at OTHER times.
    # The motion immediately surrounding the observation is excluded to prevent self-matching.
    order=np.array([len(item) for item in seq],int)
    ticks=np.repeat(np.arange(len(seq),dtype=int),order)
    points=np.vstack([xy(p) for p in seq])
    indices=np.split(np.arange(len(points)),np.cumsum(order)[:-1])
    z=np.zeros((len(points),len(seq)),np.float32)
    if len(points):
        tree=cKDTree(points)
        # Chunked radius queries also bound memory with very dense static annotations.
        for start in range(0,len(points),256):
            close=cKDTree(points[start:start+256]).sparse_distance_matrix(
                tree,3*TOL,output_type='coo_matrix')
            r,c=close.row+start,close.col
            np.maximum.at(z,(r,ticks[c]),np.exp(-.5*(close.data/TOL)**2))
        good=abs(np.arange(len(seq))[None,:]-ticks[:,None])>2*fps
        z*=good
        z-=good*(z.sum(1,keepdims=True)/np.maximum(good.sum(1,keepdims=True),1))
        z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1.e-8)
    return SetSeries(points,ticks,indices,z)


@dataclass
class Candidates:
    a:np.ndarray
    b:np.ndarray
    t:np.ndarray
    ranks:np.ndarray
    span:list
    n:int


def pairs(s,u,idx,lag,rank=True):
    aa=[];bb=[];tt=[];spans=[]
    start=0
    for t in idx:
        if t<0 or t>=len(s.indices) or t+lag<0 or t+lag>=len(u.indices):
            raise ValueError('Bad time pairing')
        p=s.indices[t];q=u.indices[t+lag]
        if not len(p) or not len(q):continue
        size=len(p)*len(q)
        aa.append(np.repeat(p,len(q)))
        bb.append(np.tile(q,len(p)))
        tt.append(np.full(size,t))
        if size>1:spans.append((start,len(p),len(q)))
        start+=size
    if not aa:return Candidates(EMPTY,EMPTY,np.empty(0,int),np.empty(0),[],len(idx))
    i,j,ts=map(np.concatenate,(aa,bb,tt))
    score=np.zeros(len(i))
    if rank:
        # A late camera consumes the corresponding late slice of its recurrence descriptor.
        left=s.features[:,max(0,-lag):len(s.indices)-max(0,lag)]
        right=u.features[:,max(0,lag):len(u.indices)-max(0,-lag)]
        for lo in range(0,len(i),1024):
            k=slice(lo,lo+1024)
            score[k]=np.einsum('ij,ij->i',left[i[k]],right[j[k]])
    return Candidates(s.points[i],u.points[j],ts,score,spans,len(idx))


def accepted(table,H):
    d=errors(table.a,table.b,H)
    benefit=weights(d)
    mask=benefit>0
    for start,m,n in table.span:
        loc=slice(start,start+m*n)
        if mask[loc].sum()>1:
            row,col=one_to_one(benefit[loc].reshape(m,n))
            mask[loc]=False
            mask[start+row*n+col]=True
    return mask,d,benefit


def measure(table,H):
    if not valid(H) or not len(table.a):
        return dict(score=0.,matches=0,times=0,p50=None,p95=None,area_a=0.,area_b=0.)
    mask,d,w=accepted(table,H)
    return dict(score=float(w[mask].sum()/max(1,table.n)),matches=int(mask.sum()),
        times=int(len(np.unique(table.t[mask]))),p50=np.median(d[mask]) if mask.any() else None,
        p95=np.quantile(d[mask],.95) if mask.any() else None,
        area_a=area(table.a[mask]),area_b=area(table.b[mask]))


def usable(table,mask):
    if len(np.unique(table.t[mask]))<4:return False
    return min(area(table.a[mask]),area(table.b[mask]))>1.e-5


def fit(table):
    if not usable(table,np.ones(len(table.a),bool)):return None
    best=None
    leading=0.
    order=np.argsort(-table.ranks,kind='stable')
    for method,indices in [(cv.USAC_PROSAC,order),(cv.USAC_MAGSAC,np.arange(len(order)))]:
        a,b=table.a[indices],table.b[indices]
        try:
            candidate,_=cv.findHomography(a,b,method,TOL,maxIters=3000,confidence=.999)
        except cv.error:
            continue
        for _ in range(3):
            if not valid(candidate):break
            mask,_,w=accepted(table,candidate)
            if not usable(table,mask):break
            score=w[mask].sum()
            if score>leading:
                best=candidate;leading=score
            candidate,_=cv.findHomography(table.a[mask],table.b[mask],0)
    return best


def train(first,second,fps,lags):
    """Temporal cross-fit for lag selection. The caller passes only the development prefix."""
    mid=len(first)//2
    folds=[(prepare(first[sl],fps),prepare(second[sl],fps)) for sl in [slice(0,mid),slice(mid,None)]]
    scores=[];saved=[]
    for lag in lags:
        tables=[pairs(a,b,grid(len(a.indices),fps),int(lag)) for a,b in folds]
        maps=[fit(table) for table in tables]
        cross=[measure(tables[i],maps[1-i]) for i in range(2)]
        scores.append(dict(delta=int(lag),cross=[r['score'] for r in cross],
                   score=float(np.mean([r['score'] for r in cross])),
                   min_score=min(r['score'] for r in cross)))
        saved.append(maps)
    # Smallest absolute delay only breaks exact ties.
    idx=max(range(len(lags)),key=lambda i:(scores[i]['score'],-abs(lags[i])))
    chosen=scores[idx]['delta']
    a,b=prepare(first,fps),prepare(second,fps)
    table=pairs(a,b,grid(len(first),fps),chosen)
    H=fit(table)
    H0=H if chosen==0 else fit(pairs(a,b,grid(len(first),fps),0))
    details=measure(table,H)
    supports=[EMPTY,EMPTY]
    diff=None
    if H is not None:
        selected=accepted(table,H)[0]
        points=table.a[selected],table.b[selected]
        supports=[hull(p) for p in points]
        if all(valid(m) for m in saved[idx]):
            fwd=[project(points[0],m) for m in saved[idx]]
            rev=[project(points[1],np.linalg.inv(m)) for m in saved[idx]]
            diff=np.quantile(np.maximum(np.linalg.norm(fwd[0]-fwd[1],axis=1),
                                         np.linalg.norm(rev[0]-rev[1],axis=1)),.95)
    cases=[]
    for (p,q),m in zip(folds,saved[idx]):
        cases.append(measure(pairs(p,q,grid(len(p.indices),fps),chosen,False),m))
    checks=dict(time_support=min(s['times'] for s in cases)>=8,
        spatial_support=min(min(s['area_a'],s['area_b']) for s in cases)>=.02,
        fold_agreement=bool(diff is not None and diff<=.05))
    order=sorted([t['score'] for t in scores],reverse=True)
    return dict(lag=chosen,lag_s=chosen/fps,folds=cases,checks=checks,ok=all(checks.values()),
                gap=order[0]-order[1] if len(order)>1 else None,stability_p95=diff,full=details,
                lag_profile=scores,H=H,H0=H0,supports=supports)


def payload(record):
    """Route-level scores only. Keep image-space geometry on the machine."""
    return {key:v for key,v in record.items() if key not in ['H','H0','supports']}
