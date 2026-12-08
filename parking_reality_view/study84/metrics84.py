"""Summarize and chart actual logs; operator locations enter only this stage."""
import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

from frames82 import VIEWS,save
from observe83 import load,stream
from media84 import model
from learner84 import RULE,ACTIVE,W,H


def overlaps(rows):
    counts=defaultdict(int)
    prior={}
    for r in rows:
        if not (1300<=r["frame"]<1830 or 1880<=r["frame"]<2458):
            continue
        frame=r["frame"]
        obs=r["modes"]["A"]["observed"]
        for v in obs:
            prev=prior.get(v["id"])
            pt=np.asarray(v["contact"])
            if prev and prev[0]==frame-1:
                delta=float(np.linalg.norm(pt-prev[1]))
                counts["adjacent_steps"]+=1
                if delta>max(24,(v["box"][2]-v["box"][0])*.62):
                    counts["discontinuous_steps"]+=1
            prior[v["id"]]=(frame,pt)
        for i,a in enumerate(obs):
            for b in obs[i+1:]:
                p=np.asarray(a["contact"])
                q=np.asarray(b["contact"])
                if np.linalg.norm(p-q)<7:
                    counts["near_coincident_object_pair_rows"]+=1
    return counts


def assignments(geometry,refs):
    if not geometry or not refs:
        return {"candidates":len(geometry),"references":len(refs),"pixels":{},"normalized":{}}
    pts=np.asarray([p for _,p in refs],float)
    candidate=np.asarray([x["center"] for x in geometry])
    dim=np.asarray([x["box_width"] for x in geometry])
    px=np.linalg.norm(candidate[:,None,:]-pts[None,:,:],axis=-1)
    n=px/np.maximum(dim[:,None],12.)
    def eval_one(M,crit):
        a,b=linear_sum_assignment(np.where(M<=crit,M,100000))
        idx=[(i,j) for i,j in zip(a,b) if M[i,j]<=crit]
        return {"count":len(idx),"median_px":float(np.median([px[i,j] for i,j in idx])) if idx else None}
    return {"candidates":len(geometry),"references":len(refs),
        "pixels":{v:eval_one(px,v) for v in (12,20,30)},"normalized":{v:eval_one(n,v) for v in (.20,.35,.50)}}


def frame_case(t,r83):
    em=load(r83/"evaluation-final"/f"{t}-historical.json")["counts"]
    old={z["frame"]:z for z in em if z["C_total"]!=z["D_total"]}
    cases=[]
    for row in stream(r83/"evaluation-final"/f"{t}.jsonl"):
        if row["frame"] in old:
            f=row["frame"]
            case=old[f]
            cases.append({"frame":f,"truth":case["truth"],"R82_total":case["C_total"],"R83_total":case["D_total"],
                "observed_R82":len(row["C"]["observed"]),"observed_R83":len(row["D"]["observed"]),
                "R82_retained_reasons":[z["reason"] for z in row["C"]["estimated"]],
                "R83_retained_reasons":[z["reason"] for z in row["D"]["estimated"]]})
    return cases


def charts(root,available):
    fig,ax=plt.subplots(3,2,figsize=(10,7),sharex=True)
    for i,t in enumerate(VIEWS):
        v=available[t]
        ts=np.array([int(k)/2 for k in v["snapshots"]])
        rows=list(v["snapshots"].values())
        park=[sum(n for index,n in q.items() if index.startswith("PARK_") and not index.endswith("_RETIRED")) for q in rows]
        routes=[sum(n for index,n in q.items() if index in ("LINK_STABLE","LINK_SUPPORTED")) for q in rows]
        confidence=[sum(n for index,n in q.items() if index in ("PARK_STABLE","PARK_SUPPORTED")) for q in rows]
        ax[i,0].plot(ts,park,".-",label="Parking candidates");ax[i,0].plot(ts,confidence,".--",label="Supported parking")
        ax[i,1].plot(ts,routes,".-",color="#237c84",label="Supported directed routes")
        ax[i,0].set_ylabel(t.replace("_"," "))
        for p in ax[i]:
             p.legend(loc="upper left",fontsize=7)
             p.grid(alpha=.22)
    for a in ax[-1]:
        a.set_xlabel("Seconds since the first observation")
    fig.tight_layout();fig.savefig(root/"initialization.png",dpi=155);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,3.8))
    x=np.arange(3);names=("A_R82","B_R83_fixed","C_progressive","D_visual_aux","E_map_display_only")
    for i,name in enumerate(names):
        ax.bar(x+(i-2)*.15,[available[t]["counts_common_56"][name]["total"]["mae"] for t in VIEWS],.14,label=name)
    ax.set_xticks(x,["Top left","Bottom left","Bottom right"])
    ax.set_ylabel("Historical count MAE")
    ax.legend(fontsize=7,ncol=2)
    ax.grid(axis="y",alpha=.2)
    fig.tight_layout();fig.savefig(root/"count-errors.png",dpi=155);plt.close(fig)


def main(r83,root):
    runs=load(root/"replay/metrics.json")
    result={}
    for t in VIEWS:
        refs=load(r83/"evaluation-final"/f"{t}-historical.json")["operator_posthoc"]["operator_points_evaluation_only"]
        end=load(root/"replay"/t/"map-2460.json")
        scene=model(end)
        eligible=[x for x in scene["parking"] if x["kind"] in ACTIVE]
        duplicate=sum(np.linalg.norm(np.asarray(x["center"])-y["center"])<min(x["box_width"],y["box_width"])*.26
                      for i,x in enumerate(scene["parking"]) for y in scene["parking"][i+1:])
        result[t]={"operator_matching_all":assignments(scene["parking"],refs),
            "operator_matching_supported":assignments(eligible,refs),
            "operator_extent_is_complete":None,
            "UNKNOWN_map_fraction":scene["unknown_fraction"],"end_nearby_duplicate_proxy_pairs":int(duplicate),
            "visual_replay_audit":overlaps(stream(root/"replay"/t/"operational.jsonl")),
            "R82_vs_R83_case_reasons":frame_case(t,r83),"review_rollback_supported_exact_checkpoints":[0,60,120,360,600,1200,1800,2460]}
    charts(root,runs["views"])
    severe=load(root/"stress/synthetic.json")
    extras={key:load(root/name) for key,name in (("field_dropout","field-dropout.json"),("browser","browser-measurements.json")) if (root/name).is_file()}
    save(root/"metrics.json",{**extras,"causal_replay":runs,"post_hoc_and_visual_audit":result,"appearance_synthetic":severe,
      "detector_reproducibility":load(root/"r82-r83-audit.json"),"batch_only_control":load(root/"batch-isolation.json"),
      "evaluation_frame_review":"R83 original 36 frames remain unlabelled",
      "deployment":"E visual-only retains baseline for field since C degrades one panel",
      "geometry_truth":None,"vehicle_identity_truth":None,"generalization_truth":None})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("r83",type=Path)
    p.add_argument("root",type=Path)
    main(**vars(p.parse_args()))
