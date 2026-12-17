"""Inference process. Only the scorer can request reference direction."""
import argparse, gc, os, platform, sys
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
from pathlib import Path
from time import perf_counter
import numpy as np, scipy
from corpus import ARMS, TEST, DEV, load_scene, observe, fingerprint
from motion import METHODS, WINDOWS, infer, windows
from sources import HERE, REPORT, digest, read, write, store

PINNED = ["PROTOCOL_ko.md","FREEZE_ko.md","sources.py","corpus.py","motion.py","measure.py",
          "blind.py","evaluate.py","judge.py"]


def guard(event,args):
    if event in ("socket.connect","socket.getaddrinfo"):
        raise PermissionError("offline MS01")


def code():
    return {key:digest(HERE/key) for key in PINNED}


def locator(number,arm):
    return store()/f"read-{number:02d}-{arm}.npz"


def arm_data(raw,number,arm):
    t,xy,col=observe(raw,number,arm,evaluation=number in TEST)
    methods=METHODS+WINDOWS if arm=="N" else METHODS
    return t,xy,col,methods


def predict(number,arm,raw):
    path=locator(number,arm)
    t,xy,col,methods=arm_data(raw,number,arm)
    oracle=arm in ("Q","K")
    inp=fingerprint(t,xy,col) if oracle else fingerprint(t,xy)
    start=perf_counter()
    tr,sign=infer(t,xy,col if oracle else None)
    if arm=="N":
        sign=np.column_stack([sign,windows(t,xy,tr)])
    elapsed=perf_counter()-start
    if len(t)!=len(tr) or sign.shape!=(len(t),len(methods)):
        raise ValueError("invalid output")
    if path.exists():
        with np.load(path,allow_pickle=False) as old:
            if not (np.array_equal(tr,old["tr"]) and np.array_equal(sign,old["sign"])):
                raise ValueError("different output; use a new store")
    else:
        with path.open("xb") as f:
            np.savez_compressed(f,tr=tr,sign=sign)
    print(number,arm,"sealed",len(t),"centers",round(elapsed,2),"s",flush=True)
    return dict(input=inp,output=fingerprint(tr,sign),methods=list(methods),
                observations=len(t),oracle_links=oracle)


def run(fold,subset=None):
    sys.addaudithook(guard)
    cases=DEV if fold=="dev" else TEST
    if subset and not set(subset)<=set(cases):
        raise ValueError("different split")
    lock=code()
    for number in subset or cases:
        raw=load_scene(number)
        entries={}
        for arm in (ARMS if fold=="test" else ["N","K","Q","S"]):
            entries[arm]=predict(number,arm,raw)
        if entries["K"]["observations"]!=entries["N"]["observations"]:
            raise ValueError("different controls")
        item=dict(pins=raw.files,arms=entries,code=lock)
        file=store()/f"seal-{number:02d}.json"
        if file.exists() and item!=read(file):
            raise ValueError("changed code or streams")
        write(file,item)
        del raw
        gc.collect()
    if all((store()/f"seal-{i:02d}.json").exists() for i in cases):
        records={}
        for number in cases:
            item=read(store()/f"seal-{number:02d}.json")
            if item.pop("code")!=lock:
                raise ValueError("mixed code")
            records[str(number)]=item
        if code()!=lock:
            raise ValueError("code changed")
        write(store()/f"{fold}-seal.json",dict(records=records,code=lock,python=platform.python_version(),
              numpy=np.__version__,scipy=scipy.__version__,fold=fold))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("fold",choices=["dev","test"])
    ap.add_argument("--scenes",nargs="+",type=int)
    o=ap.parse_args()
    run(o.fold,o.scenes)
