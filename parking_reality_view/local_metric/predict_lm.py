"""Seal estimates before access to scoring references. Never write observations to Git."""
import argparse,os,sys,gc,platform
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
from data_lm import (DEV,TEST,REPORT,OLD,UPSTREAM,HERE,BASE,
                     offline,store,check_scene,digest,write,read)
from metric import fit,map_points
from scene_lm import camera,stream,sensor,first_view,VIEWS,CHALLENGE
from corpus import load_scene,fingerprint
from motion import METHODS,infer,associate
from units import canonical
import numpy as np, scipy

MAPS=("Z","S","A","P","D","C","L","H","B","E","F","G")
SHAPE={"P":"base","D":"scrambled","C":"clean","L":"sparse","H":"half",
       "B":"bias","E":"severe","F":"few"}
MOTION=("raw","Z","S","A","P","G")
READ=("T","M","T8")
SCALE=4.375
PITCH=2.67


def views(i):
    return ("A",) if i in DEV else VIEWS+(CHALLENGE,)


def pins():
    new=["PROTOCOL_ko.md","FREEZE_ko.md","data_lm.py","scene_lm.py","metric.py",
         "predict_lm.py","score_lm.py","decision.py","audit_lm.py"]
    return {"source":{k:digest(HERE/k) for k in new},
            "prior":{k:digest(OLD/k) for k in UPSTREAM+("audit.py",)}}


def file(i,lens):
    return store()/f"estimate-{i:02d}-{lens}.npz"


def can(h):
    return h if h is not None else np.full((3,3),np.nan)


def estimate(t,p,panels):
    # No true positions, per-car sizes, links or view name here.
    _,pitch=canonical(t,p)
    spacing=None if pitch is None else np.diag([PITCH/pitch,PITCH/pitch,1.])
    models={"Z":spacing}
    for mode in ("S","A"):
        models[mode]=fit(panels["base"],mode)
    for mode,setting in SHAPE.items():
        models[mode]=fit(panels[setting],"P")
    return models


def signs(t,p,frozen,transforms):
    result=np.full((len(t),len(MOTION),len(READ)),2,np.int8)
    for k,key in enumerate(MOTION):
        x=p if key=="raw" else SCALE*map_points(transforms[key],p)
        if not np.isfinite(x).all():
            continue
        # The legacy argument "oracle" fixes *automatically* inferred links here.
        same,y=infer(t,x,oracle=frozen)
        if not np.array_equal(frozen,same):
            raise ValueError("reassociated")
        result[:,k]=y[:,[METHODS.index(m) for m in READ]]
    return result


def setup(raw,quads,i,lens):
    h=camera(raw,lens)
    panels={k:sensor(quads,h,i,k) for k in SHAPE.values()}
    return h,panels


def make(i,lens,raw,quads):
    h,panels=setup(raw,quads,i,lens)
    t,p,_,=stream(raw,i,lens)
    stream_hash=fingerprint(t,p,*panels.values())
    models=estimate(t,p,panels)
    # Known camera: a separate diagnostic only. Never used by the fit.
    models["G"]=np.linalg.inv(h)
    frozen=associate(t,p)
    y=signs(t,p,frozen,models)
    block=np.stack([can(models[m]) for m in MAPS])
    path=file(i,lens)
    output=fingerprint(block,frozen,y)
    if path.exists():
        with np.load(path,allow_pickle=False) as old:
            if fingerprint(old["h"],old["tr"],old["y"])!=output:
                raise ValueError("new workspace required")
    else:
        with path.open("xb") as dst:
            np.savez_compressed(dst,h=block,tr=frozen,y=y)
    print("sealed",i,lens,len(t),"observations",len(panels["base"]),"base marks",flush=True)
    return {"input":stream_hash,"output":output,"points":len(t),
            "marks":{k:len(v) for k,v in panels.items()},
            "accepted":{m:models[m] is not None for m in MAPS}}


def run(stage):
    sys.addaudithook(offline)
    cases=DEV if stage=="dev" else TEST
    pin=pins()
    manifest={"code":pin,"phase":stage,"base":BASE,"python":platform.python_version(),
              "numpy":np.__version__,"scipy":scipy.__version__,"maps":list(MAPS),
              "motion":list(MOTION),"methods":list(READ),"scenes":{}}
    for i in cases:
        check_scene(i)
        raw=load_scene(i)
        q=first_view(i,raw)
        record={v:make(i,v,raw,q) for v in views(i)}
        manifest["scenes"][str(i)]={"raw":raw.files,"views":record}
        del raw,q
        gc.collect()
    if pin!=pins():
        raise ValueError("changed code")
    path=store()/f"{stage}-seal.json"
    if path.exists() and read(path)!=manifest:
        raise ValueError("do not change an existing seal")
    write(path,manifest)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("dev","test"))
    run(ap.parse_args().stage)
