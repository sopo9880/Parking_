"""Stress actual observations with artificial detection gaps and unmodified video pixels."""
import argparse
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np

from audit81 import bind
from frames82 import VIEWS,save
from learner84 import ACTIVE
from observe83 import load,stream
from replay84 import Evidence,make_aided


def stage(a,Lifecycle,stress,tile):
    feed=list(stream(a.r83/"observations"/f"{tile}.jsonl"))
    packaged=[{"rows":r["input"]} for r in feed]
    all_cases=stress.scenes(packaged)
    chosen=[]
    picked=set()
    for mode,gap,t,target in all_cases:
        if (mode,gap) in picked:
            continue
        picked.add((mode,gap))
        chosen.append((mode,gap,t,target))
    wanted={i for _,s,t,_ in chosen for i in range(t-32,t+round(2*s)+8)}
    video=cv.VideoCapture(str(a.r83/"reality-view"/tile/"cctv.mp4"))
    frames={}
    begin=min(wanted)
    video.set(cv.CAP_PROP_POS_FRAMES,begin)
    try:
        for n in range(begin,max(wanted)+1):
            ok,im=video.read()
            if not ok:
                raise OSError(f"Case video ended at {n}")
            if n in wanted:
                frames[n]=im
    finally:
        video.release()
    graph=load(a.r81/"lifecycle"/tile/"graph.json")
    with np.load(a.r81/"lifecycle"/tile/"structure.npz") as array:
        original=array["structure"]
    maps=load(a.root/"replay"/tile/"checkpoints.json")
    clock=[x["tick"] for x in maps]
    cls=make_aided(Lifecycle)
    result=[]
    for status,seconds,t,target in chosen:
        n=round(2*seconds)
        start=t-12
        map_at=maps[max(0,bisect_right(clock,start-1)-1)]
        progressive={"slots":[{"id":i,"center":v["center"],"vehicle_bbox_proxy":v["geometry"]}
                                for i,v in enumerate(map_at["elements"]) if v["type"]=="PARK" and v["state"] in ACTIVE]}
        A=Lifecycle("F_RAW",graph,original)
        C=Lifecycle("F_RAW",progressive)
        D=cls("F_RAW",graph,original)
        ev=Evidence()
        D.image_evidence=ev
        for k in range(t-32,start):
            ev.begin(frames[k],feed[k]["direct"])
            ev.finish()
        out={m:[] for m in ("A","C","D")}
        old=[]
        ids=[]
        for j,k in enumerate(range(start,t+n+8)):
            original_rows=feed[k]["input"]
            visible=[r for r in original_rows if not(t<=k<t+n and str(r["id"])==target)]
            old.append({str(r["id"]) for r in original_rows})
            ids.append({str(r["id"]):str(r["id"]) for r in visible})
            # Mask matching direct boxes too. The pixel guard still sees the unmodified image.
            hidden=[r["box"] for r in original_rows if str(r["id"])==target and t<=k<t+n]
            direct=[r for r in feed[k]["direct"] if r["box"] not in hidden]
            ev.begin(frames[k],direct)
            for key,engine in (("A",A),("C",C),("D",D)):
                out[key].append(engine.step(j,visible,feed[k]["glare"]))
            ev.finish()
        scores={k:stress.score(out[k],engine.events,old,ids,target,set(range(12,12+n)))
                for k,engine in (("A",A),("C",C),("D",D))}
        result.append({"start_tick":t,"seconds":seconds,"motion":status,"scores":scores})
    return result


def main(a):
    bind(a.root,.55)
    from lifecycle import Lifecycle
    import stress
    stats={}
    for tile in VIEWS:
        results=stage(a,Lifecycle,stress,tile)
        stats[tile]={"cases":len(results),"aggregate":{k:{"recovery":float(np.mean([x["scores"][k]["recovery_fraction"] for x in results])),
            "extra_rows":sum(x["scores"][k]["extra"] for x in results),
            "proxy_ID_changes":sum(x["scores"][k]["id_switches"] for x in results),
            "proxy_wrong_merges":sum(x["scores"][k]["wrong_merges"] for x in results)}
            for k in ("A","C","D")},"experiments":results}
    save(a.root/"field-dropout.json",{"source":"original detection IDs are replay proxies, not annotation",
        "selection":"first available case per motion state and gap duration per panel","views":stats})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","r81","r83"):
        p.add_argument(k,type=Path)
    main(p.parse_args())
