"""Development only. No access to other scenes through this entry point."""
import argparse
import numpy as np
from corpus import DEV, observe, load_scene, store
from motion import infer, Options, METHODS
from measure import reference, measure
from sources import write


def develop(scene,cfg,arm):
    if scene not in DEV or arm not in ("N","K","Q","S"):
        raise ValueError("not development data")
    cache=store()/f"dev-{scene}-{arm}.npz"
    if not cache.exists():
        raw=load_scene(scene)
        t,pos,col=observe(raw,scene,arm)
        labels,count,pins=reference(scene)
        if pins!=raw.files:
            raise ValueError("inconsistent development files")
        np.savez(cache,t=t,pos=pos,col=col,labels=labels,count=count)
    with np.load(cache,allow_pickle=False) as z:
        t,pos,col,lab,cnt=[z[k] for k in ("t","pos","col","labels","count")]
    track,y=infer(t,pos,col if arm in ("Q","K") else None,cfg)
    return measure(lab,int(cnt),t,col,track,y)


def display(scenes):
    print("totals",sum(v["n"] for v in scenes),"events",sum(v["rev"] for v in scenes),"steps",flush=True)
    for method in METHODS:
        row=[v["findings"][method] for v in scenes]
        h,p,n=sum(x["hit"] for x in row),sum(x["pred"] for x in row),sum(v["n"] for v in scenes)
        print(method,h,p,n,"P/R/F",*[round(v,3) for v in (h/max(1,p),h/max(1,n),2*h/max(1,p+n))],
              "FP", {k:sum(x["fp_class"][k] for x in row) for k in row[0]["fp_class"]},
              "samples", {k:sum(x["samples"][k] for x in row) for k in row[0]["samples"]},flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--arm",default="N",choices=["N","K","Q","S"])
    ap.add_argument("--cfg",nargs="*",default=[])
    args=ap.parse_args()
    opts=Options(**{k:float(v) for k,v in (s.split("=") for s in args.cfg)})
    records=[]
    for number in DEV:
        d=develop(number,opts,args.arm)
        print("dev",number,"switch",d["switches"],"M",d["findings"]["M"]["hit"],
              d["findings"]["M"]["pred"],d["n"],flush=True)
        records.append(d)
    display(records)
    write(store()/f"dev-{args.arm}.json",records)
