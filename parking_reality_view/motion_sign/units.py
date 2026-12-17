"""Supplementary unsigned scale experiment. The primary study is left untouched."""
from blind import (np, TEST, METHODS, guard, sys, arm_data, load_scene, fingerprint,
                   code, store, write, read, HERE, digest, infer)
from scipy.spatial import cKDTree
import argparse
from pathlib import Path

ARMS=("NZ","NH","ND","NL","BZ","CZ","SZ")
COLS=("M","T")


def scale_code():
    return {**code(),**{n:digest(HERE/n) for n in
                    ["units.py","UNITS_ko.md","units_eval.py","adapter.py","scale_math.py"]}}


def canonical(t,xy,thin=False):
    """Return unknown for too little evidence. No explicit pixel fallback."""
    if len(t)==0:
        return None,None
    clock=t-t[0]
    rng=np.random.default_rng(82821)
    pitch=[]
    for step in range(50):
        a,b=clock.searchsorted([step,step+1])
        p=np.unique(xy[a:b],axis=0)
        if thin:
            p=p[rng.choice(len(p),size=len(p)//2,replace=False)]
        if len(p)>=3:
            pitch.append(np.median(cKDTree(p).query(p,k=2)[0][:,1]))
    if len(pitch)<25:
        return None,None
    r=float(np.median(pitch))
    if not np.isfinite(r) or r<=0:
        return None,None
    origin=np.median(xy[:clock.searchsorted(1)],axis=0)
    out=np.round((xy-origin)*(18.7/r),8)
    return out,r


def transform(t,xy,level):
    if level=="H":
        return xy*.5,None
    if level=="D":
        return xy*2,None
    if level not in ["Z","L"]:
        raise ValueError("condition")
    return canonical(t,xy,thin=level=="L")


def where(i,mode):
    return store()/f"scale-{i:02d}-{mode}.npz"


def run(scene):
    lock=scale_code()
    source=load_scene(scene)
    record={}
    last=None
    for mode in ARMS:
        if last!=mode[0]:
            t,xy,_,_=arm_data(source,scene,mode[0])
            last=mode[0]
        x,pitch=transform(t,xy,mode[1])
        if x is None:
            raise ValueError("unsupported input; do not discard")
        equal=[]
        if mode[1]=="Z":
            for ratio in (.5,2.):
                obj,_=canonical(t,xy*ratio)
                equal.append(bool(np.array_equal(obj,x)))
        tr,sign=infer(t,x)
        select=sign[:,[METHODS.index(c) for c in COLS]]
        item=dict(input=fingerprint(t,x),output=fingerprint(tr,select),pitch=pitch,
                  same=equal,observed=len(t))
        path=where(scene,mode)
        if path.exists():
            with np.load(path,allow_pickle=False) as z:
                if fingerprint(z["tr"],z["sign"])!=item["output"]:
                    raise ValueError("already sealed differently")
        else:
            with path.open("xb") as f:
                np.savez_compressed(f,tr=tr,sign=select)
        record[mode]=item
        print(scene,mode,"sealed",flush=True)
    if scale_code()!=lock:
        raise ValueError("code changed")
    write(store()/f"scale-{scene:02d}.json",dict(code=lock,pins=source.files,arms=record))


def site():
    import os
    from adapter import read_existing, events, match, REVERSE
    streams,n=read_existing(Path(os.environ["MS_BOX_CACHE"]))
    support=0
    same=0
    n0=nz=paired=0
    by_ratio=[0,0]
    for panel in streams:
        t=panel[:,0].astype(np.int32)
        c=(panel[:,1:3]+panel[:,3:5])/2
        ix=np.lexsort((c[:,1],c[:,0],t))
        t,c=t[ix],c[ix]
        x,_=canonical(t,c)
        rawtrack,rawsign=infer(t,c)
        raw=events(t,rawtrack,ix,rawsign[:,METHODS.index("M")]==REVERSE)
        n0+=len(raw)
        if x is None:
            continue
        support+=1
        tr,y=infer(t,x)
        cur=events(t,tr,ix,y[:,METHODS.index("M")]==REVERSE)
        nz+=len(cur)
        paired+=len(match(raw,cur)[0])
        for j,r in enumerate((.5,2.)):
            x2,_=canonical(t,c*r)
            tr2,y2=infer(t,x2)
            other=events(t,tr2,ix,y2[:,METHODS.index("M")]==REVERSE)
            by_ratio[j]+=len(other)
            same+=int(np.array_equal(x,x2) and np.array_equal(tr,tr2) and np.array_equal(y,y2))
    write(store()/"scale-site.json",dict(views=len(streams),eligible=support,comparisons=2*support,
           identical=same,raw=n0,normalized=nz,joined=paired,scaled=by_ratio,ground_truth=None))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--scenes",nargs="+",type=int,choices=TEST)
    ap.add_argument("--site",action="store_true")
    opt=ap.parse_args()
    sys.addaudithook(guard)
    if opt.site:
        site()
    if opt.scenes:
        for i in opt.scenes:
            run(i)
        if all((store()/f"scale-{i:02d}.json").exists() for i in TEST):
            rows={}
            for i in TEST:
                entry=read(store()/f"scale-{i:02d}.json")
                if entry.pop("code")!=scale_code():
                    raise ValueError("mixed pipeline")
                rows[str(i)]=entry
            write(store()/"scale-seal.json",dict(code=scale_code(),records=rows))
