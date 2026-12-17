"""Offline diagnostic only. No images, time records, boxes or track IDs are exported."""
import os, sys
from pathlib import Path
from blind import guard, read, store, write
from sources import digest, HERE
from motion import infer, METHODS, REVERSE, UNSURE
from measure import events, match
import json
import numpy as np


def read_existing(path):
    # Read just the public prior pin; do not import or run older software.
    import ast
    spec=(HERE.parent/"assignment_bounds"/"ab_store.py").read_text("utf-8")
    checks=next(ast.literal_eval(node.value) for node in ast.parse(spec).body
                if isinstance(node,ast.Assign) and getattr(node.targets[0],"id","")=="SOURCES")
    if digest(path)!=checks["site"]:
        raise ValueError("not the earlier camera cache")
    ticks=[]
    panels=[[],[],[]]
    with path.open(encoding="utf-8") as src:
        for line in src:
            time,views=json.loads(line)
            if not 6500<=time<=12300 or time%2:
                continue
            ticks.append(time)
            for stream,boxes in zip(panels,views,strict=True):
                b=np.asarray(boxes,float).reshape(-1,6)
                stream.extend((len(ticks)-1,*z) for z in b[:,:4])
    if ticks!=list(range(6500,12301,2)):
        raise ValueError("different sensor clock")
    return [np.asarray(p,float) for p in panels],len(ticks)


def measure_stream(panel,kind):
    t=panel[:,0].astype(np.int32)
    c=(panel[:,1:3]+panel[:,3:5])/2
    if kind=="foot":
        c[:,1]=panel[:,4]
    if kind=="half":
        c*=.5
    if kind=="double":
        c*=2.
    if kind=="reflected":
        c[:,0]=864.-c[:,0]
    i=np.lexsort((c[:,1],c[:,0],t))
    track,labels=infer(t[i],c[i])
    m=labels[:,METHODS.index("M")]
    # Stable row numbers within this file, not a vehicle identity.
    proposals=events(t[i],track,i,m==REVERSE)
    result=dict(tracks=len(np.unique(track)),proposed=len(proposals),
                uncertain=int((m==UNSURE).sum()),flagged=int((m==REVERSE).sum()))
    return result,proposals


def run():
    sys.addaudithook(guard)
    streams,n=read_existing(Path(os.environ["MS_BOX_CACHE"]))
    out={}
    for kind in ("center","foot","half","double","reflected"):
        reports,lists=zip(*(measure_stream(stream,kind) for stream in streams))
        if kind=="center":
            anchor=lists
        totals={k:sum(r[k] for r in reports) for k in reports[0]}
        totals["paired"]=sum(len(match(p,q)[0]) for p,q in zip(anchor,lists))
        out[kind]=totals
    summary=dict(panels=3,ticks_per_panel=n,seen=sum(len(s) for s in streams),streams=out,
                 labeling="unverified",ground_truth=None,unique_count=None,joined=False)
    write(store()/"transfer.json",summary)
    print("Aggregate stability diagnostic recorded. No camera labels or image exports.")


if __name__=="__main__":
    run()
