"""Blind registration from anonymous 2-D points. The estimator sees no scene or camera metadata."""
from itertools import combinations
from collections import defaultdict
import numpy as np
from scipy.spatial import Delaunay, ConvexHull, cKDTree, QhullError
import cv2

SHAPE = (864,486)
PAIRS = ((0,1),(0,2),(1,2))
LOCAL_RADIUS = .25
SUPPORT = 8
MIN_AREA = .02


def array(x):
    a = np.asarray(x,dtype=np.float64).reshape(-1,2)
    if not np.isfinite(a).all():
        raise ValueError('Invalid image point')
    return a


def homogeneous(pts):
    return np.column_stack((pts,np.ones(len(pts))))


def project(h, x):
    v = homogeneous(x) @ h.T
    return v[:,:2]/np.where(v[:,2:] > 1.e-12,v[:,2:],np.nan)


def normalize(coords):
    """Lengths stay in equivalent 864x486 pixels; sorting removes detector order as a signal."""
    p = array(coords)
    order = np.lexsort((p[:,1],p[:,0]))
    return p[order],order


def quads(pts):
    """One convex cyclic order per adjacent-triangle quadrilateral."""
    if len(pts)<4:
        return np.empty((0,4),int)
    try:
        triangulation = Delaunay(pts)
    except QhullError:
        return np.empty((0,4),int)
    rows = set()
    for i,neighbor in enumerate(triangulation.neighbors):
        for j in neighbor:
            if j>i:
                rows.add(tuple(sorted(set(triangulation.simplices[i])|set(triangulation.simplices[j]))))
    if not rows:
        return np.empty((0,4),int)
    candidates = np.array(sorted(rows))
    centered = pts[candidates]
    centered = centered-centered.mean(1,keepdims=True)
    rings = np.take_along_axis(candidates,np.argsort(np.arctan2(centered[:,:,1],centered[:,:,0]),axis=1),axis=1)
    p = pts[rings]
    d = np.roll(p,-1,axis=1)-p
    e = np.roll(d,-1,axis=1)
    area = d[:,:,0]*e[:,:,1]-d[:,:,1]*e[:,:,0]
    return rings[(area>1.e-6).all(1)]


def basis(pts, indices):
    """Map the three projective basis vectors and [1,1,1] to four corners."""
    f = homogeneous(pts)[indices].transpose(0,2,1)
    m = f[:,:,:3]
    scale = np.linalg.solve(m, f[:,:,3:4])
    return m*scale.transpose(0,2,1)


def hull(x):
    if len(x)<3:
        return None
    try:
        return ConvexHull(x)
    except QhullError:
        return None


def coverage(x):
    g = hull(x)
    return 0. if g is None else float(g.volume/np.prod(SHAPE))


def inside(x,poly):
    return (x@poly[:,:2].T+poly[:,2] <= 1e-6).all(1)


def spacing(pts):
    if len(pts)<2:
        # A solitary point cannot testify about local spacing.
        return np.zeros(len(pts))
    return cKDTree(pts).query(pts,k=2)[0][:,1]


def candidate_sets(left, right, mats, reverse, block=512):
    """Generate symmetric one-to-one transfer pairs and their residuals.

    A valid endpoint is closer than 1/4 of its own nearest-neighbor distance
    in both planes. Thus two sources cannot be accepted for the same target.
    """
    a = homogeneous(left)
    b = homogeneous(right)
    tree = cKDTree(right)
    ar, br = spacing(left)*LOCAL_RADIUS, spacing(right)*LOCAL_RADIUS
    for base in range(0,len(mats),block):
        hs = mats[base:base+block]
        q = a @ hs.transpose(0,2,1)
        q = q[:,:,:2]/np.maximum(q[:,:,2:],1.e-12)
        k, i = np.nonzero((q[:,:,0]>=0)&(q[:,:,1]>=0)&(q[:,:,0]<=SHAPE[0])&(q[:,:,1]<=SHAPE[1]))
        if not len(k):
            continue
        dist, j = tree.query(q[k,i])
        sel = dist < br[j]
        k,i,j,dist = k[sel],i[sel],j[sel],dist[sel]
        old = np.einsum('ijk,ik->ij',reverse[base+k],b[j])
        err = np.linalg.norm(old[:,:2]/np.maximum(old[:,2:],1.e-12)-left[i],axis=1)
        sel = (old[:,2]>1.e-12)&(err<ar[i])
        k,i,j = k[sel],i[sel],j[sel]
        cost = dist[sel]/br[j]+err[sel]/ar[i]
        n = np.bincount(k,minlength=len(hs))
        total = np.bincount(k,weights=cost,minlength=len(hs))
        offset = n.cumsum()
        for m in np.flatnonzero(n>=SUPPORT):
            win = slice(offset[m]-n[m],offset[m])
            yield int(base+m), tuple(zip(i[win].tolist(),j[win].tolist())),float(total[m])


def match(h, pts1, pts2, domain=None):
    """Apply a fixed transform inside its support only. No late rematching or identity memory."""
    a,b = array(pts1), array(pts2)
    if not len(a) or not len(b):
        return []
    if domain is None:
        da,db = np.ones(len(a),bool),np.ones(len(b),bool)
    else:
        da,db = inside(a,domain[0]),inside(b,domain[1])
    inv = np.linalg.inv(h)
    first = project(h,a)
    second = project(inv,b)
    dx = np.linalg.norm(first[:,None]-b[None,:],axis=-1)
    dy = np.linalg.norm(second[None,:]-a[:,None],axis=-1)
    ok = (dx<spacing(b)[None,:]*LOCAL_RADIUS)&(dy<spacing(a)[:,None]*LOCAL_RADIUS)
    ok &= da[:,None]&db[None,:]
    assert (ok.sum(0)<=1).all() and (ok.sum(1)<=1).all()
    return np.argwhere(ok).tolist()


def cover(p,q,links):
    i,j=np.asarray(links).T
    return [coverage(p[i]),coverage(q[j])]


def fit(pts1,pts2):
    """Inputs are anonymous XYs only. Returns a model or a specific rejection, with no ID merges."""
    left,p = normalize(pts1)
    right,q = normalize(pts2)
    diag = dict(reason='insufficient_points',tests=0,peak=0,qualified=0)
    if min(len(left),len(right))<SUPPORT:
        return diag
    a,b = quads(left),quads(right)
    if not len(a) or not len(b):
        return {**diag,'reason':'collinear_or_no_quad'}
    b = np.vstack([np.roll(b,i,axis=1) for i in range(4)])
    ma, mb = basis(left,a), basis(right,b)
    mats = (mb[None]@np.linalg.inv(ma)[:,None]).reshape(-1,3,3)
    backward = (ma[:,None]@np.linalg.inv(mb)[None]).reshape(-1,3,3)
    diag['tests'] = len(mats)
    fits = list(candidate_sets(left,right,mats,backward))
    diag.update(reason='insufficient_support', qualified=len(fits))
    if not fits:
        return diag
    fits.sort(key=lambda f:(-len(f[1]), f[2], f[0]))
    iref,winner,_ = fits[0]
    peak = len(winner)
    diag.update(peak=peak,area=cover(left,right,winner))
    chosen = set(winner)
    near = (set(z[1]) for z in fits[1:] if len(z[1])>=peak-1)
    if any(2*len(f & chosen)<peak for f in near):
        return {**diag,'reason':'incompatible_alternative'}
    if min(diag['area'])<MIN_AREA:
        return {**diag,'reason':'narrow_support'}
    # Do not require the minimum-residual seed itself to come from either
    # half. Two independent four-vertex seeds must both support the winner.
    witnesses = []
    result = None
    for i,pairs,_ in fits:
        if len(pairs)*5<4*peak:
            break
        common = chosen.intersection(pairs)
        if len(common)*5<4*peak:
            continue
        aa,bb = set(a[i//len(b)]),set(b[i%len(b)])
        # Robust to numerical degeneracies: seed pairs themselves must pass.
        seed = set(zip(a[i//len(b)].tolist(),b[i%len(b)].tolist()))
        if not seed <= common:
            continue
        for ca,cb,cs,old in witnesses:
            if ca & aa or cb & bb:
                continue
            valid = old & common
            if len(valid)>=SUPPORT and len(valid)*5>=4*peak and (seed|cs)<=valid:
                result = sorted(valid)
                break
        if result:
            break
        witnesses.append((aa,bb,seed,common))
    if not result:
        return {**diag,'reason':'no_disjoint_confirmation'}
    u,v = np.asarray(result).T
    h,_ = cv2.findHomography(left[u],right[v],method=0)
    if h is None or not np.isfinite(h).all() or abs(np.linalg.det(h))<1.e-14:
        return {**diag,'reason':'unstable_refit'}
    if (homogeneous(left[u])@h[2]).mean()<0:
        h=-h
    final = sorted(set(result)&set(map(tuple,match(h,left,right))))
    if len(final)<SUPPORT or len(final)*5<4*peak or min(cover(left,right,final))<MIN_AREA:
        return {**diag,'reason':'support_lost_after_refit'}
    return {**diag,'reason':'proposed','matrix':h.tolist(),
            'pairs':[[int(p[i]),int(q[j])] for i,j in final]}


def train(views):
    if len(views)!=3:
        raise ValueError('Exactly three views required')
    return [fit(views[i],views[j]) for i,j in PAIRS]


def domains(views, models):
    out=[]
    for (l,r),obj in zip(PAIRS,models,strict=True):
        if obj['reason']!='proposed':
            out.append(None)
            continue
        pts = np.array(obj['pairs'])
        out.append(tuple(hull(array(views[q])[target]).equations.copy()
                  for q,target in ((l,pts[:,0]),(r,pts[:,1]))))
    return out


def groups(edges):
    """No transitive pooling without a clique and no camera reused in any group."""
    adjacency = defaultdict(set)
    for (l,r),pairs in zip(PAIRS,edges,strict=True):
        for i,j in pairs:
            u,v = (l,i),(r,j)
            adjacency[u].add(v)
            adjacency[v].add(u)
    unseen = set(adjacency)
    joins,conflicts = [],[]
    while unseen:
        todo = [min(unseen)]
        group = set()
        while todo:
            u=todo.pop()
            if u in group:
                continue
            group.add(u)
            todo.extend(adjacency[u]-group)
        unseen -= group
        accept = (len({k for k,i in group})==len(group) and
                  all(len(adjacency[v])==len(group)-1 for v in group))
        (joins if accept else conflicts).append([list(v) for v in sorted(group)])
    return joins,conflicts


def predict(views,models,polygons):
    edges = [[] if domain is None else match(np.array(m['matrix']),views[i],views[j],domain)
             for (i,j),m,domain in zip(PAIRS,models,polygons,strict=True)]
    joins,conflicts = groups(edges)
    total = sum(map(len,views))
    return dict(raw=total,union=total-sum(len(q)-1 for q in joins),pairs=edges,
                joins=joins,conflicts=conflicts)
