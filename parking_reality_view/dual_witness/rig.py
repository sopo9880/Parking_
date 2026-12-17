"""Simulation boundary. World, reference transforms and identities never reach the solver."""
from dataclasses import dataclass
import numpy as np
from config_dw import need, sources, cache, store, digest
from corpus import load_scene
from predict import first, hash_rows
from scene_lm import project


@dataclass
class Eye:
    transform: np.ndarray
    bounds: np.ndarray
    offset: int
    marks: np.ndarray
    # Ground-truth source indices are returned separately for post-hoc scoring only.
    def capture(self,world,instability,jitter,fixed,dropout,begin,seconds):
        # local time zero corresponds to world tick 7+offset
        n=seconds*5
        ix=np.arange(n)+begin*5+7+self.offset
        x=world[ix]
        b=self.bounds
        valid=(x[...,0]>=b[0])&(x[...,0]<=b[1])&(x[...,1]>=b[2])&(x[...,1]<=b[3])
        valid&=fixed[None,:]&~dropout[ix]
        r,c=np.nonzero(valid)
        y=project(self.transform,x[r,c]+instability[c])+jitter[ix[r],c]
        y=np.round(y,4)
        idx=np.lexsort((y[:,1],y[:,0],r))
        return (r[idx].astype(np.int32),y[idx]), c[idx].astype(np.int32)


def original(sn):
    """Consume the same five individually hash-verified public numerical files as AT01."""
    files=sources(sn)
    hh={k:digest(v) for k,v in files.items()}
    # A small reproducible cache accelerates multiple virtual captures.
    key=store()/f'local-scene-{sn:02d}.npz'
    if key.exists():
        with np.load(key,allow_pickle=False) as obj:
            need(dict(zip(sorted(hh),obj['pins'].tolist()))==hh,'source changed')
            x,q=obj['x'],obj['q']
            need(hash_rows(dict(x=x,q=q))==str(obj['fingerprint']),'changed cache')
    else:
        centers,q=first(files)
        with cache(files['scene'].parent):
            s=load_scene(sn)
        need(all(s.files[f.name]==hh[k] for k,f in files.items()),'pins')
        x=s.x
        need(np.array_equal(centers,x[0,np.isfinite(x[0,:,0])]),'first frame')
        with key.open('xb') as fp:
            np.savez_compressed(fp,x=x,q=q,pins=np.array([hh[k] for k in sorted(hh)]),
                                fingerprint=hash_rows(dict(x=x,q=q)))
    need(len(x)>=1170,'short sequence')
    return x,q,hh


def rectangle(q,k):
    p=q.mean(1)
    lo,hi=np.quantile(p,[.01,.99],axis=0)
    gap=hi-lo
    intervals=[(-.08,.46),(.15,.85),(.54,1.08)]
    if k==1:
        intervals=[(-.09,.47),(.17,.83),(.53,1.09)]
    if k==2:
        intervals=[(-.08,.39),(.25,.75),(.61,1.08)]
    return [np.array([lo[0]+a*gap[0],lo[0]+b*gap[0],lo[1]-.12*gap[1],hi[1]+.12*gap[1]])
            for a,b in intervals]


def lens(rng,b):
    angle=rng.uniform(-np.pi,np.pi)
    c,s=np.cos(angle),np.sin(angle)
    R=np.array([[c,-s],[s,c]])
    d=rng.uniform(5.,8.5)
    squash=rng.uniform(.52,.82)
    skew=rng.uniform(-.15,.15)
    tilt=rng.uniform(.2,.52)/100
    origin=(b[::2]+b[1::2])/2+rng.uniform(-6,6,2)
    L=np.eye(3)
    L[:2,:2]=R
    L[:2,2]=-R@origin
    T=np.array([[1.,0.,rng.uniform(780,1130)],[0.,1.,rng.uniform(405,665)],[0.,0.,1.]])
    return T@np.array([[d,skew*d,0.],[0.,-d*squash,0.],[0.,tilt,1.]])@L


def eye_for(q,rng,H,b,off):
    z=q.mean(1)
    keep=(z[:,0]>=b[0])&(z[:,0]<=b[1])&(z[:,1]>=b[2])&(z[:,1]<=b[3])
    keep&=rng.random(len(q))<.65
    marks=project(H,q[keep])
    c=marks.mean(1,keepdims=True)
    marks=c+(marks-c)*np.exp(rng.normal(0,.06,(len(c),1,2)))
    marks+=rng.normal(0,.60,marks.shape)
    wrong=rng.random(len(c))<.06
    marks[wrong]=np.roll(marks[wrong],1,axis=1)
    return Eye(H,b,int(off),np.round(marks[rng.permutation(len(c))],5))


def sample(world,q,sn,k,i,windows=((0,30),(36,80),(130,80))):
    """Deliberately separate every camera's noise and visibility, even for the same car."""
    root=np.random.SeedSequence([710229,sn,k])
    rng=np.random.default_rng(root.spawn(3)[i])
    b=rectangle(q,k)[i]
    H=lens(rng,b)
    e=eye_for(q,rng,H,b,rng.integers(-5,6))
    clutter=rng.uniform(b[::2],b[1::2],(4,2))
    n=max(a+j for a,j in windows)*5+13
    x=np.concatenate((world[:n],np.broadcast_to(clutter,(n,len(clutter),2))),1)
    fixed=rng.random(x.shape[1])>=.16
    fixed[-len(clutter):]=True
    bias=rng.normal(0,.125,(x.shape[1],2))
    jitter=rng.normal(0,.41,x.shape)
    gaps=rng.random(x.shape[:2])<.075
    bursts=rng.random(x.shape[:2])<.003
    for shift in range(6):
        gaps[shift:]|=bursts[:n-shift]
    streams=[e.capture(x,bias,jitter,fixed,gaps,start,sec) for start,sec in windows]
    return e,[x[0] for x in streams],[x[1] for x in streams]


def truth(a,b):
    """Scoring metadata kept out of witness.py. Convention: tb = ta + delta."""
    area=np.column_stack([a.bounds,b.bounds])
    box=np.r_[area[0].max(),area[1].min(),area[2].max(),area[3].min()]
    return box,a.offset-b.offset
