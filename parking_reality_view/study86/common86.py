"""Evaluation-only operator point correspondence between configured and automatic scopes."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment

from frames82 import INDICES, VIEWS, geometry, panel_quads, save
from observe83 import load, stream
from replay86 import graph_at


def run(a):
    layout=load(a.legacy/"execution.json")
    old_by_tick=defaultdict(dict)
    for r in stream(a.legacy/"inference"/"predictions.jsonl"):
        if r["supported"] and abs(2*r["pts"]-round(2*r["pts"]))<=.09:
            old_by_tick[round(2*r["pts"])][r["local"]]=r["state"]
    grid=np.asarray(load(a.monitor)["monitor_grid"]["grid_xy"])
    current=[geometry(panel_quads(grid)[i])[:2] for i in INDICES]
    held=load(a.r81/"historical"/"historical-points.json")
    metrics={}
    for index,cam in enumerate(VIEWS):
        name=f"cctv{index+1}"
        old=layout["rois"][name]
        w,h=old["output_size"]
        corners=np.asarray(old["points"],np.float32)
        corners=np.array([corners[np.argmin(corners.sum(axis=1))],corners[np.argmax(np.diff(corners,axis=1)*-1)],
                         corners[np.argmax(corners.sum(axis=1))],corners[np.argmax(np.diff(corners,axis=1))]])
        to_source=cv.getPerspectiveTransform(np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]),corners)
        M,(out_w,out_h)=current[index]
        M=np.diag([480/out_w,270/out_h,1.])@M@to_source
        refs=[r for r in layout["registry"] if r["cctv"]==name]
        all_points=cv.perspectiveTransform(np.asarray([[r["point"]] for r in refs],np.float32),M)[:,0,:]
        point={r["local_id"]:p for r,p in zip(refs,all_points,strict=True)}
        snapshots=list(graph_at(a.r84/"replay"/cam))
        valid={r["tick"] for r in held[cam]["historical"]}
        trials={str(limit):Counter() for limit in (20,35,50)}
        for record in stream(a.events/f"{cam}.jsonl"):
            t=record["tick"]
            if t not in valid:
                continue
            current_legacy=old_by_tick[t]
            possible=[key for key in current_legacy if key in point]
            learned=max((v for v in snapshots if v[0]<=t),key=lambda x:x[0])[1]
            if not possible or not learned:
                continue
            raw=np.linalg.norm(np.subtract(np.array([p["center"] for p in learned])[:,None],
                                 np.array([point[x] for x in possible])[None,:]),axis=2)
            for limit in (20,35,50):
                big=1e4
                ij=linear_sum_assignment(np.where(raw<=limit,raw,big))
                trial=trials[str(limit)]
                trial["frame_has_both_proposals_and_supported_references"]+=1
                for i,j in zip(*ij,strict=True):
                    if raw[i,j]>limit:
                        continue
                    state=record["occupancy"][learned[i]["space_id"]]["state"]
                    comparator=current_legacy[possible[j]]
                    trial["joined_frames_slots"]+=1
                    trial[f"{state}|{comparator}"]+=1
        metrics[cam]=trials
    save(a.out,{"gates_px":[20,35,50],"camera":metrics,"annotated_geometry_truth":None,
       "scope":"Historical supported R76 state vs automatic candidate evidence after inference; legacy points projected into same image coordinate frame. Spatial correspondence is a one-to-one proximity proxy, not ground truth."})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("legacy","monitor","r81","r84","events","out"):
        p.add_argument(k,type=Path)
    run(p.parse_args())
