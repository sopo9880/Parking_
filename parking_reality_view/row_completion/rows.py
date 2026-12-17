"""RC01. Predict *candidate positions*, never occupancy, from one set of anonymous quads."""
import numpy as np
from settings import METHODS
from metric import fit, edges, map_points


def orientation(q):
    """Robust axial orientation; do not infer vehicle nose."""
    a,b=edges(q)
    length=np.linalg.norm(a,axis=1)
    width=np.linalg.norm(b,axis=1)
    v=np.where((length>=width)[:,None],a,b)
    long=np.maximum(length,width)
    short=np.minimum(length,width)
    valid=(long>=2.7)&(long<=7.4)&(short>=1.0)&(short<=3.6)&(long>=1.25*short)
    if valid.sum()<6:
        return None
    v=v/np.maximum(1e-10,long[:,None])
    w=v[valid]
    # Axial mean, followed by inlier refit. Eigenvector sign is immaterial.
    unit=np.linalg.eigh(w.T@w)[1][:,-1]
    inlier=valid&(np.abs(v@unit)>=np.cos(np.deg2rad(26)))
    w=v[inlier]
    if len(w)<6 or 2*len(w)<valid.sum():
        return None
    unit=np.linalg.eigh(w.T@w)[1][:,-1]
    if unit[1]<0:
        unit=-unit
    R=np.array([[unit[1],unit[0]],[-unit[0],unit[1]]])
    return q[inlier].mean(1)@R, R


def linefit(x,y):
    u=x-x.mean()
    m=(u@y)/max(1e-8,u@u)
    return m,float(np.median(y-m*x))


def rows(points):
    """Extract near-parallel lines. One witness is consumed by at most one row."""
    out=[]
    p=points[np.lexsort((points[:,1],points[:,0]))]
    slopes=np.tan(np.deg2rad(np.arange(-9,9.1,.75)))
    tol=1.18
    while len(p)>=3:
        x,y=p.T
        best=(-1,-1)
        for m in slopes:
            z=np.sort(y-m*x)
            diff=np.searchsorted(z,z+2*tol,side='right')-np.arange(len(z))
            ix=int(np.argmax(diff))
            if (diff[ix],-abs(m))>best:
                best=(diff[ix],-abs(m))
                a=m
                b=(z[ix]+z[ix+diff[ix]-1])*.5
        if best[0]<3:
            break
        keep=np.abs(y-a*x-b)<=tol+1e-8
        for _ in range(3):
            a,b=linefit(x[keep],y[keep])
            new=np.abs(y-a*x-b)<=tol
            if new.sum()<3 or np.array_equal(new,keep):
                break
            keep=new
        line=p[keep]
        if len(line)>=3 and np.ptp(line[:,0])>=3.3 and abs(a)<=.25:
            out.append(line)
        p=p[~keep]
    return out


def support(line):
    """All short chords, including nonconsecutive pairs."""
    x=line[:,0]
    d=x[None,:]-x[:,None]
    return d[(d>1.25)&(d<17.5)]


def evidence(d,scale):
    ratio=d[:,None]/scale
    mult=np.rint(ratio)
    valid=(mult>=1)&(mult<=7)
    strength=np.exp(-.5*((ratio-mult)/.14)**2)
    return np.sum(valid*strength/np.sqrt(np.maximum(mult,1)),axis=0)


def periodic(groups):
    """A scene-wide mode, then conservative per-row shrinkage."""
    if not groups:
        return []
    spans=[support(line) for line in groups]
    d=np.concatenate(spans)
    if len(d)<8:
        return [None]*len(groups)
    scales=np.arange(1.80,3.351,.01)
    values=evidence(d,scales)
    p=scales[values.argmax()]
    if values.max()<.21*len(d) or p<=1.805 or p>=3.345:
        return [None]*len(groups)
    near=scales[np.abs(scales-p)<=.11*p]
    pitches=[]
    for chords in spans:
        score=evidence(chords,near)-3.0*((near-p)/(.115*p))**2
        pitches.append(float(near[score.argmax()]))
    return pitches


def complete(groups,mode):
    if mode=='R':
        pitches=periodic(groups)
    else:
        pitches=[dict(F=2.5,F265=2.65,F285=2.85,M=2.5)[mode]]*len(groups)
    out=[]
    for row,(line,p) in enumerate(zip(groups,pitches)):
        if p is None:
            continue
        for u,v in zip(line,line[1:]):
            ratio=(v[0]-u[0])/p
            n=round(ratio)
            if not 2<=n<=7 or abs(n-ratio)>.40 or (mode=='M' and n!=2):
                continue
            for k in range(1,n):
                out.append((u+(v-u)*(k/n),row,p))
    return out


def filter_columns(candidates,groups):
    """V: abstain when a well-observed cross-row band has no nearby witness."""
    keep=[]
    for q,j,pitch in candidates:
        n=0
        for i,g in enumerate(groups):
            if i!=j and g[0,0]<q[0]<g[-1,0]:
                if np.min(np.abs(g[:,0]-q[0]))<=.68*pitch:
                    break
                n+=1
        else:
            if n>=3:
                continue
        keep.append((q,j,pitch))
    return keep


def propose(marks):
    """Return image coordinates, preserving all direct observations as a separate channel."""
    marks=np.asarray(marks,float)
    H=fit(marks,'P')
    result={key:np.empty((0,2)) for key in METHODS}
    result['O']=marks.mean(1)
    if H is None:
        return result
    mapped=map_points(H,marks)
    axial=orientation(mapped)
    if axial is None:
        return result
    aligned,R=axial
    groups=rows(aligned)
    for mode in METHODS:
        if mode=='V':
            candidates=filter_columns(candidates,groups)
        else:
            candidates=complete(groups,mode)
        if candidates:
            xy=np.array([c[0] for c in candidates])@R.T
            K=np.linalg.inv(H)
            z=xy@K[2,:2]+K[2,2]
            if np.any(~np.isfinite(z)) or np.any(z<1e-7):
                raise ValueError('singular inverse')
            result[mode]=(xy@K[:2,:2].T+K[:2,2])/z[:,None]
    return result
