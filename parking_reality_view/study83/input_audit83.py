"""Audit the detector input-size and preprocessing factors without selecting a camera profile."""
import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment

import detect82
from frames82 import VIEWS,save
from observe83 import load
from score82 import count_stats,hist_data


def consistent(a,b):
    if not a or not b:
        return 0
    overlap=np.asarray([[detect82.iou(x["box"],y["box"]) for y in b] for x in a])
    i,j=linear_sum_assignment(-overlap)
    return sum(int(overlap[x,y]>=.5) for x,y in zip(i,j))


def shape_counts(frames,ticks):
    by_class=Counter()
    fractions=[]
    for t in ticks:
        for p in frames[t]:
            x,y,u,v=p["box"]
            by_class[str(p["class"])]+=1
            fractions.append([v-y,x<3 or y<3 or u>477 or v>267,p["score"]])
    a=np.asarray(fractions)
    return {"class_counts":by_class,"median_height_px":float(np.median(a[:,0])) if len(a) else None,
            "edge_fraction":float(a[:,1].mean()) if len(a) else None,"median_confidence":float(np.median(a[:,2])) if len(a) else None}


def main(a):
    r82=a.r82
    if a.execute:
        detect82.ARMS=(detect82.Arm("remaining_factorial_native480",model="yolov8m",transform="native",imgsz=480),)
        detect82.main(SimpleNamespace(frames=r82/"frames",monitor=a.monitor,weights=r82/"weights",legacy=a.legacy,
            output=a.root/"sizing-check",arms=None,dev=False))
    d=hist_data([r82/"sweep",r82/"factorial-followup",a.root/"sizing-check"])
    source={"R77_480":"v8m_r77_480","R77_960":"v8m_r77","native_480":"remaining_factorial_native480","native_960":"v8m"}
    history=load(a.r81/"historical/historical-points.json")
    method_profiles={v:d[m][0] for v,m in source.items()}
    view={}
    for tile in VIEWS:
        expected=history[tile]["historical"]
        t=[x["tick"] for x in expected]
        truth=[x["truth"] for x in expected]
        rows={label:d[arm][1][tile] for label,arm in source.items()}
        summary={}
        for name,out in rows.items():
            chosen=sorted(out)
            dev=[i for i in chosen if i<1200]
            consecutive=[(i,i+1) for i in chosen if i+1 in out]
            support=sum(min(len(out[i]),len(out[j])) for i,j in consecutive)
            summary[name]={"counting":count_stats([len(out[i]) for i in t],truth),
                           "dev_box_statistics":shape_counts(out,dev),
                           "continuity_proxy_adjacent_same_holdout_clip":{
                               "adjacent_pairs":len(consecutive),"matched_over_box_count_min":
                                   sum(consistent(out[i],out[j]) for i,j in consecutive)/max(support,1),
                               "mean_abs_count_change":float(np.mean([abs(len(out[i])-len(out[j])) for i,j in consecutive]))}}
        left,right=rows["R77_480"],rows["native_960"]
        together=sum(consistent(left[i],right[i]) for i in t)
        left_use=sum(len(left[i]) for i in t)
        right_use=sum(len(right[i]) for i in t)
        view[tile]={"variants":summary,
                    "T0_R77_480_vs_native_960_box_agreement_IoU_05":{
                       "matching_pairs":together,"only_R77_480":left_use-together,"only_native_960":right_use-together},
                    "official_pipeline":"native_960"}
    save(a.root/"detector-audit.json",{"views":view,"predictor_runs":method_profiles,
         "conclusion":"Fixed common native profile, exploratory sensitivity only. Persistence overlaps are associations, not vehicle truth.",
         "selection":"No model or camera-wide settings picked using historical reference."})

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","r81","r82","monitor","legacy"):
        p.add_argument(n,type=Path)
    p.add_argument("--execute",action="store_true")
    main(p.parse_args())
