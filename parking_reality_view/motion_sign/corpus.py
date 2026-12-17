"""Create observation-only inputs; never open vehicle heading/speed here."""
import hashlib, os
from dataclasses import dataclass
import numpy as np
from scipy.signal import lfilter
from sources import digest, name, read, store

DEV = [1,2,10,11]
AM = [12,13,14,16,18,20]
PM = [22,23,26,27,29,30]
TEST = AM+PM
TYPES = {"Car","Medium Vehicle","Bus"}
ARMS = ["N","K","Q","B","C","S"]
# angle deg, vertical scale, perspective term; no image boundary cropping
LENSES = {"A":(0,.82,.22),"N":(34,.62,.43),"B":(-49,.54,.48),"C":(148,.71,.32)}


def fingerprint(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        b=np.ascontiguousarray(a)
        h.update(str((b.shape,b.dtype.str)).encode("ascii"))
        h.update(memoryview(b).cast("B"))
    return h.hexdigest()


@dataclass
class Scene:
    x: np.ndarray          # original t, unordered reference point, xy
    moving_pool: int       # includes all vehicle agents (not just current movers)
    files: dict


def load_scene(number,need_reference=False):
    folder=store()/"annotations"
    pins={}
    def load(key):
        path=folder/name(number,key)
        pins[path.name]=digest(path)
        return read(path)
    scene,agents,frames,objects=map(load,["scene","agents","frames","obstacles"])
    ids=[k for k in sorted(agents) if agents[k]["type"] in TYPES]
    static=[k for k in sorted(objects) if objects[k]["type"] in TYPES]
    if set(scene["agents"])!=set(agents) or set(scene["obstacles"])!=set(objects):
        raise ValueError("incomplete scene graph")
    ordered=sorted(frames,key=lambda k:frames[k]["timestamp"])
    if any(abs(frames[k]["timestamp"]-j*.04)>1e-5 for j,k in enumerate(ordered)):
        raise ValueError("timestamps")
    nf=len(ordered)
    ticks={k:j for j,k in enumerate(ordered)}
    if ordered[0]!=scene["first_frame"] or ordered[-1]!=scene["last_frame"]:
        raise ValueError("bounds")
    n=len(ids)
    table=np.full((nf,n,2 if not need_reference else 4),np.nan)
    instances=load("instances")
    for c,key in enumerate(ids):
        token=agents[key]["first_instance"]
        prev=""
        last=-1
        while token:
            row=instances[token]
            j=ticks[row["frame_token"]]
            if row["agent_token"]!=key or row["prev"]!=prev or j<=last:
                raise ValueError("instance chain")
            table[j,c,:2]=row["coords"]
            if need_reference:
                table[j,c,2:]=row["heading"],row["speed"]
            last=j
            prev,token=token,row["next"]
        if prev!=agents[key]["last_instance"]:
            raise ValueError("last")
    if need_reference:
        return table,len(static),pins
    del instances, frames
    x=np.empty(((nf+4)//5,n+len(static),2))
    x[:,:n]=table[::5]
    x[:,n:]=np.array([objects[k]["coords"] for k in static])
    if np.any(np.isfinite(x[:,:,0])!=np.isfinite(x[:,:,1])):
        raise ValueError("invalid center")
    return Scene(x,n,pins)


def observe(scene,number,arm,*,evaluation=False):
    """Synthetic image-plane center stream. Only indexing for the scorer keeps identity."""
    assert arm in ARMS
    lens = arm if arm in ("B","C") else ("N" if evaluation else "A")
    angle,s,k=LENSES[lens]
    theta=np.deg2rad(angle)
    p=scene.x-np.nanmedian(scene.x[0],axis=0)
    u=p[:,:,0]*np.cos(theta)-p[:,:,1]*np.sin(theta)
    v=p[:,:,0]*np.sin(theta)+p[:,:,1]*np.cos(theta)
    d=1+k*v/100
    if np.nanmin(d)<.35:
        raise ValueError("invalid projection")
    a=np.stack([960.+7*(u+.10*v)/d,540.-7*s*v/d],axis=2)
    gen=np.random.default_rng(503903+number)
    if arm!="Q":
        rho=.60
        noise=gen.normal(size=a.shape)
        noise[1:]*=np.sqrt(1-rho**2)
        a+=(.88 if arm=="S" else .36)*lfilter([1.],[1.,-rho],noise,axis=0)
        drop=gen.random(d.shape)<(.15 if arm=="S" else .04)
        begin=gen.random(d.shape)<(.009 if arm=="S" else .002)
        for off in range(8 if arm=="S" else 3):
            drop[off:] |= begin[:len(a)-off]
        a[drop]=np.nan
    a=np.round(a,3)
    rows,cols=np.nonzero(np.isfinite(a[:,:,0]))
    pos=a[rows,cols]
    ix=np.lexsort((pos[:,1],pos[:,0],rows))
    return rows[ix].astype(np.int32),pos[ix],cols[ix].astype(np.int32)
