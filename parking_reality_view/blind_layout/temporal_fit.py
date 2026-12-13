"""After the blind geometry test, inspect support from a frozen, unlabeled temporal procedure.

The module only sees initial automatic positions and the links formed on the
initial calendar split. It does not receive official location IDs or occupancy.
"""
from collections import defaultdict
from itertools import combinations
from time import perf_counter
import numpy as np
import cv2
from scipy.spatial import Delaunay, QhullError

from storage import ROOT, read, save, sha, code, private_dir
from layout import SUPPORT, LOCAL_RADIUS, spacing, array, project, groups
from field_fit import checked, prepare

FILE = ROOT/'temporal-private.json'
PROG = ('storage.py','layout.py','temporal_fit.py','field_fit.py')
OPTIONS = ('bottom_plane','bottom_local','center_plane','center_local')


def map_inside(x, idx, xi, y, idy, mode):
    """Predict locations only for points in the convex hull of other trusted inputs."""
    z = x[xi]
    q = x[idx]
    target = y[idy]
    if len(q)<4:
        return None
    try:
        grid=Delaunay(q)
    except QhullError:
        return None
    simplex=grid.find_simplex(z)
    valid=simplex>=0
    output=np.full((len(z),2),np.nan)
    if not valid.any():
        return output,valid
    if mode=='plane':
        h,_=cv2.findHomography(q,target,method=0)
        if h is not None and np.isfinite(h).all():
            h*=(1 if (q@h[2,:2]+h[2,2]).mean()>=0 else -1)
            output[valid]=project(h,z[valid])
    elif mode=='local':
        # Barycentric coordinates of a held-out point, local affine interpolation.
        ind=simplex[valid]
        bary=np.einsum('ijk,ik->ij',grid.transform[ind,:2],z[valid]-grid.transform[ind,2])
        weights=np.column_stack([bary,1-bary.sum(1)])
        output[valid]=np.einsum('ij,ijk->ik',weights,target[grid.simplices[ind]])
    else:
        raise ValueError(mode)
    return output,valid


def correspondence(p,q,pairs,mode):
    a,b=np.array(pairs,dtype=int).T
    u=map_inside(p,a,np.arange(len(p)),q,b,mode)
    v=map_inside(q,b,np.arange(len(q)),p,a,mode)
    if u is None or v is None:
        return None
    alpha,ipos=u
    beta,jpos=v
    err1=np.linalg.norm(alpha[:,None]-q[None,:],axis=-1)
    err2=np.linalg.norm(beta[None,:]-p[:,None],axis=-1)
    ok=(err1<LOCAL_RADIUS*spacing(q)[None,:])&(err2<LOCAL_RADIUS*spacing(p)[:,None])
    assert (ok.sum(0)<=1).all() and (ok.sum(1)<=1).all()
    return ipos,jpos,err1,err2,ok


def analyze(p,q,links,mode):
    checks=[]
    for k,(i,j) in enumerate(links):
        # Hold out the entire anchor correspondence, not only its label.
        z=correspondence(p,q,links[:k]+links[k+1:],mode)
        if z is None or not(z[0][i] and z[1][j]):
            checks.append(dict(pair=[i,j],inside=False))
            continue
        _,_,a,b,ok=z
        first=a[i,j]
        second=b[i,j]
        unambig=(np.isfinite([first,second]).all() and (a[i]<=first).sum()==1 and (b[:,j]<=second).sum()==1)
        checks.append(dict(pair=[i,j],inside=True,first=bool(unambig),strict=bool(ok[i,j]),
                err=float(max(first,second)) if np.isfinite([first,second]).all() else None))
    inner=[r for r in checks if r['inside']]
    eligible=len(inner)>=4 and all(r['strict'] for r in inner)
    z=correspondence(p,q,links,mode)
    suggested=[]
    if z is not None:
        left,right=map(set,zip(*links))
        suggested=[[int(i),int(j)] for i,j in np.argwhere(z[-1]) if i not in left and j not in right]
    return dict(holdouts=checks,eligible=eligible,proposed=suggested)


def bridge(views, edges, proposal):
    ids=list(combinations(views,2))
    linksets=[sorted(set(tuple(p) for p in edges[key]+proposal[key])) for key in ids]
    joined,ambiguous=groups(linksets)
    accepted=[]
    for group in joined:
        for (a,i),(b,j) in combinations(group,2):
            pair=views[a],views[b]
            if [i,j] in proposal[pair]:
                accepted.append([[pair[0],i],[pair[1],j]])
    return accepted, len(ambiguous)


def run():
    private_dir()
    cv2.setNumThreads(1)
    start=perf_counter()
    data,parent=checked('trios')
    out={}
    for triple,record in data['models'].items():
        views=record['views']
        endpoints=list(combinations(views,2))
        edges={key:[] for key in endpoints}
        for (a,i),(b,j) in record['retained']:
            edges[(a,b)].append([i,j])
        out[triple]={}
        for option in OPTIONS:
            endpoint,method=option.split('_')
            pts={c:array(prepare(record['locations'][str(c)],endpoint)) for c in views}
            candidates,filtered,stats={},{},{}
            for (a,b),links in edges.items():
                candidates[a,b]=[]
                filtered[a,b]=[]
                if len(links)<SUPPORT:
                    continue
                result=analyze(pts[a],pts[b],links,method)
                stats[str(a)+'-'+str(b)]=result
                candidates[a,b]=result['proposed']
                if result['eligible']:
                    filtered[a,b]=result['proposed']
            added,conflicts=bridge(views,edges,candidates)
            gated,blocked=bridge(views,edges,filtered)
            out[triple][option]=dict(checks=stats,potential=added,eligible=gated,
                                      conflicts=conflicts,blocked=blocked)
    digest=save(FILE,out)
    lock=dict(parent=parent,code=code(*PROG),sealed=digest,sets=len(out),
              seconds=perf_counter()-start)
    save(ROOT/'temporal-seal.json',lock)
    print(lock)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run()
