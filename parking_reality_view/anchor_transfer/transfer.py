"""Anonymous repeated image locations only. No reference patch, timestamp, vehicle or slot ID."""
from itertools import combinations
import numpy as np
from scipy.spatial import Delaunay,QhullError,distance

def xy(boxes):
    a=np.asarray(boxes,float).reshape(-1,4)
    if not np.isfinite(a).all() or np.any(a[:,:2]>=a[:,2:]):raise ValueError('invalid box')
    return (a[:,:2]+a[:,2:])/2

def transform(x,y,q,mode):
    x,y,q=map(lambda v:np.asarray(v,float).reshape(-1,2),(x,y,q))
    out=np.full_like(q,np.nan)
    if len(x)<3 or min(np.linalg.matrix_rank(x-x.mean(0)),np.linalg.matrix_rank(y-y.mean(0)))<2:return out
    if mode=='T':return q+np.median(y-x,axis=0)
    if mode=='A':
        return np.c_[q,np.ones(len(q))]@np.linalg.lstsq(np.c_[x,np.ones(len(x))],y,rcond=None)[0]
    if mode!='L':raise ValueError(mode)
    if len(np.unique(x,axis=0))!=len(x):return out
    try: tri=Delaunay(x)
    except QhullError:return out
    idx=tri.find_simplex(q,tol=1.e-10)
    for n in np.flatnonzero(idx>=0):
        i=idx[n];w=tri.transform[i,:2]@(q[n]-tri.transform[i,2])
        weights=np.r_[w,1-w.sum()]
        if weights.min()>=-1.e-9:out[n]=weights@y[tri.simplices[i]]
    return out

def choose(pred,query,target):
    # Spacing includes every observed location in the target, not only unused choices.
    if not len(query) or len(target)<2:return {}
    local=distance.cdist(target,target)
    np.fill_diagonal(local,np.inf);spacing=local.min(1);out={}
    for i,q in enumerate(pred):
        if not np.isfinite(q).all():continue
        d=np.linalg.norm(target[query]-q,axis=1);v=d.min()
        hit=np.flatnonzero(np.isclose(d,v,atol=1.e-10,rtol=0))
        if len(hit)!=1:continue
        j=int(query[hit[0]])
        if spacing[j]>1.e-10 and v<=.4*spacing[j]+1.e-10:out[i]=j
    return out

def propose(x,y,seeds,mode):
    seeds=sorted(seeds)
    if len(seeds)<3:return []
    i,j=np.asarray(seeds).T
    if len(set(i))!=len(i) or len(set(j))!=len(j):raise ValueError('support must be one-to-one')
    u=np.array(sorted(set(range(len(x)))-set(i)),dtype=int)
    v=np.array(sorted(set(range(len(y)))-set(j)),dtype=int)
    if not len(u) or not len(v):return []
    if mode=='N': j=np.roll(j,-1);mode='L'
    p=choose(transform(x[i],y[j],x[u],mode),v,y)
    r=choose(transform(y[j],x[i],y[v],mode),u,x)
    reverse={int(v[k]):val for k,val in r.items()}
    return sorted((int(u[k]),b) for k,b in p.items() if reverse.get(b)==u[k])

def run(models):
    rows=[]
    for a,b in combinations(range(1,10),2):
        c=min(set(range(1,10))-{a,b})
        model=models['-'.join(map(str,sorted((a,b,c))))]
        loc=model['locations'];x,y=xy(loc[str(a)]),xy(loc[str(b)])
        seeds=sorted((i,j) for (s,i),(t,j) in model['retained'] if (s,t)==(a,b))
        hold=seeds[2::3];train=sorted(set(seeds)-set(hold))
        rows.append(dict(a=a,b=b,c=c,seeds=seeds,shapes=[len(x),len(y)],
            novel={m:propose(x,y,seeds,m) for m in 'TALN'},hold=hold,
            check={m:propose(x,y,train,m) for m in 'TAL'}))
    return rows
