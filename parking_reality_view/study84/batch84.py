"""Hold native frame pixels fixed while changing YOLO GPU batch at the R82 discrepancy."""
import argparse
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from detect82 import ARMS,infer,iou,load_model,normalized
from frames82 import INDICES,VIEWS,geometry,native_frames,panel_quads,save
from observe83 import checksum,load


def run(a):
    arm=next(q for q in ARMS if q.name=="v8m")
    if checksum(a.weight)!="5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5":
        raise RuntimeError("Unexpected detector weight")
    grid=np.asarray(load(a.monitor)["monitor_grid"]["grid_xy"])
    quads=[panel_quads(grid)[i] for i in INDICES]
    h=[geometry(q)[:2] for q in quads]
    deck={}
    with closing(native_frames(a.video)) as source:
        for t,frame in enumerate(source):
            if 1940<=t<=1943:
                deck[t]=[cv.warpPerspective(frame,M,d) for M,d in h]
            if t==1943:
                break
    if len(deck)!=4:
        raise RuntimeError("Failed to recover original boundary frames")
    pipelines={"same_pixels_batch3":deck[1940],"same_pixels_batch12":[im for t in deck for im in deck[t]],
               "same_pixels_batch12_identical_repeats":deck[1940]*4}
    reference=[315.5,54.535,414.5,95.436]
    result={}
    for mode,images in pipelines.items():
        model=load_model(arm,a.weight)
        # Equivalent image coordinates; score floor lowered only in the diagnostic.
        levels={}
        for conf in (.25,.18):
            rows=infer(model,replace(arm,conf=conf),images)[2]
            d=normalized(rows,images[2],"native",quads[2])
            point=max(d,key=lambda x:iou(x["box"],reference),default=None)
            levels[str(conf)]={"counts":len(d),"target_confidence":point["score"] if point and iou(point["box"],reference)>=.65 else None}
        result[mode]=levels
        del model
        torch.cuda.empty_cache()
    save(a.out/"batch-isolation.json",{"frame":1940,"tile":"bottom_right","same_immutable_pixels":True,"results":result})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("video","weight","monitor","out"):
        p.add_argument(n,type=Path)
    run(p.parse_args())
