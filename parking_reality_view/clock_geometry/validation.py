"""Independent time-shift controls and support checks. No refitting in this module."""
from itertools import combinations
import numpy as np
from scipy.spatial import cKDTree

from align import (TOL,EMPTY,inside,project,weights,valid,one_to_one,grid)


def collate(first,second,region):
    t=np.arange(len(first))
    points,clocks=[],[]
    for data,poly in zip((first,second),region):
        p=np.vstack(data)
        mask=inside(poly,p)
        points.append(p[mask])
        clocks.append(np.repeat(t,list(map(len,data)))[mask])
    return points,clocks


def all_shifts(p,q,s,r,H,n):
    """Compute an exact null over the entire window, including repeated detections.
    A point in first[time] is compared with second[(time+shift) % n].
    The temporal roll does not modify the spatial homography or holdout support.
    """
    scores=np.zeros(n)
    times=np.zeros(n,int)
    if not valid(H) or not len(p) or not len(q):
        return scores,times,np.empty(0,int),np.empty(0,int)
    close=cKDTree(project(p,H)).sparse_distance_matrix(cKDTree(q),TOL,output_type='coo_matrix')
    i,j=close.row,close.col
    err=np.maximum(close.data,np.linalg.norm(p[i]-project(q,np.linalg.inv(H))[j],axis=1))
    good=err<TOL
    i,j,w=i[good],j[good],weights(err[good])
    if not len(i):return scores,times,i,j
    # A time pair can contain several competing observations.
    ids=s[i]*n+r[j]
    order=np.argsort(ids)
    cuts=np.r_[0,np.flatnonzero(np.diff(ids[order]))+1,len(order)]
    rows=np.zeros(len(order),bool)
    for a,b in zip(cuts[:-1],cuts[1:]):
        ix=order[a:b]
        if len(ix)==1:
            rows[ix]=True
            continue
        _,x=np.unique(i[ix],return_inverse=True)
        _,y=np.unique(j[ix],return_inverse=True)
        z=np.zeros((max(x)+1,max(y)+1))
        z[x,y]=w[ix]
        u,v=one_to_one(z)
        z.fill(0)
        z[u,v]=1
        rows[ix]=z[x,y]>0
    lead=order[cuts[:-1]]
    times=np.bincount((r[j[lead]]-s[i[lead]])%n,minlength=n)
    shift=(r[j]-s[i])%n
    scores=np.bincount(shift[rows],weights=w[rows],minlength=n)/n
    m=rows&(shift==0)
    return scores,times,i[m],j[m]


def temporal(first,second,fps,model,delay=None):
    lag=model['lag'] if delay is None else delay
    H=model['H']
    idx=grid(len(first),fps)
    al,bl=[first[t] for t in idx],[second[t+lag] for t in idx]
    (p,q),(s,r)=collate(al,bl,model['supports'])
    total=len(idx)
    scores,times,i,j=all_shifts(p,q,s,r,H,total)
    if len(i):
        errors=np.maximum(np.linalg.norm(project(p[i],H)-q[j],axis=1),
                 np.linalg.norm(project(q[j],np.linalg.inv(H))-p[i],axis=1))
        p95=np.quantile(errors,.95)
        hit_times=np.unique(s[i])
        blocks,counts=np.unique(hit_times//round(fps*20),return_counts=True)
        maxshare=counts.max()/len(hit_times)
    else:
        p95=None;blocks=[];maxshare=None
    assert int(times[0])==len(np.unique(s[i]))
    delta=np.minimum(np.arange(total),total-np.arange(total))
    null=scores[delta>=20*fps]
    pval=(1+np.sum(null>=scores[0]-1.e-12))/(1+len(null)) if valid(H) and len(null) else 1.
    return dict(frames=total,source=len(p),target=len(q),possible_H=bool(valid(H)),
        matched_frames=int(times[0]),matches=len(i),matched_p95=p95,
        score=scores[0],blocks=len(blocks),max_block_share=maxshare,
        shifts=len(null),null_mean=null.mean() if len(null) else None,
        null_p95=np.quantile(null,.95) if len(null) else None,
        p=float(pval),considered=bool(valid(H) and len(null) and len(p) and len(q)))


def correct(rows):
    prev=0.
    for n,entry in enumerate(sorted(rows,key=lambda r:r['p'])):
        prev=min(1.,max(prev,(len(rows)-n)*entry['p']))
        entry['holm']=prev
        entry['pass_time']=bool(entry['considered'] and prev<=.05 and entry['matched_frames']>=20 and
                 entry['blocks']>=5 and entry['max_block_share'] is not None and entry['max_block_share']<=.5)


def consistency(u,v):
    """Only compare transfers inside both development convex hulls."""
    yy,xx=np.mgrid[0:270:3,0:480:3]
    grid=np.c_[xx.ravel(),yy.ravel()]/480
    errors=[]
    for side in [0,1]:
        mask=np.ones(len(grid),bool)
        loc=[]
        for obj in [u,v]:
            if not valid(obj['H']):return dict(usable=False,p95=None,reason='no_mapping')
            pred=project(grid, np.linalg.inv(obj['H']) if side else obj['H'])
            mask&=inside(obj['supports'][side],grid)&inside(obj['supports'][1-side],pred)
            loc.append(pred)
        if not mask.any():return dict(usable=False,p95=None,reason='no_common_support')
        errors.append(np.linalg.norm(loc[0][mask]-loc[1][mask],axis=-1))
    delta=abs(u['lag_s']-v['lag_s'])
    e95=max(np.quantile(e,.95) for e in errors)
    return dict(usable=bool(e95<=.05 and delta<=.5),p95=e95,delta_lag_s=delta,
                points=[len(e) for e in errors])
