"""Local causal motion-triggered YOLO replay on the entire monitor clip."""
import argparse
from collections import Counter
from itertools import combinations
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2 as cv
import numpy as np
import torch
from ultralytics import YOLO, __version__ as yolo_version

from survey import CAMS,COUNT
from tracks import MotionTracker,make_box,color_similarity,W,H

PRIMARY_SHA="5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5"
MOTION_AREA=120
SUPPORTED_CLASSES=(2,3,5,7)


def gray(image):
    return cv.cvtColor(cv.resize(image,(216,122),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)


def pred(model,frame):
    result=model.predict(frame,device=0,verbose=False,imgsz=960,conf=.25,iou=.60,
                         classes=list(SUPPORTED_CLASSES),quantize=16)[0]
    return [make_box(frame,b,c,s) for b,c,s in zip(result.boxes.xyxy.cpu().numpy(),
               result.boxes.cls.cpu().numpy(),result.boxes.conf.cpu().numpy(),strict=True)]


def speed_observed(path,tick):
    keep=[p for p in path if p["time_s"]>=tick/2-5]
    out={}
    for a,b in zip(keep[:-1],keep[1:]):
        if b["time_s"]-a["time_s"]!=.5:
            continue
        first,last=np.asarray(a["box"]),np.asarray(b["box"])
        center=lambda x:np.array([(x[0]+x[2])/2,x[3]])
        width=max(first[2]-first[0],last[2]-last[0],14)
        out[round(2*b["time_s"])]=float(np.linalg.norm(center(last)-center(first))/width)
    return out


def same_motion(a,b,tick):
    if a.box.kind!=b.box.kind or color_similarity(a.box.color,b.box.color)<.91:
        return False
    one,two=speed_observed(a.path,tick),speed_observed(b.path,tick)
    for lag in range(-2,3):
        keys=[i for i in one if i+lag in two]
        if len(keys)<7:
            continue
        x,y=np.array([(one[i],two[i+lag]) for i in keys]).T
        if min(np.std(x),np.std(y))<.04 or min(np.max(x),np.max(y))<.14:
            continue
        if np.corrcoef(x,y)[0,1]>=.88 and .45<=x.max()/y.max()<=2.2:
            return True
    return False


def propose_current(trackers,tick):
    pairs=[]
    for a,b in combinations(CAMS,2):
        for p in trackers[a].active.values():
            for q in trackers[b].active.values():
                if p.last>=tick-1 and q.last>=tick-1 and same_motion(p,q,tick):
                    pairs.append(((a,p.eid),(b,q.eid)))
    use=Counter(k for p in pairs for k in p)
    return [p for p in pairs if all(use[k]==1 for k in p)]


def replay(root,weights,output,flow_guard=False):
    with weights.open("rb") as file:
        digest=hashlib.file_digest(file,"sha256").hexdigest()
    if digest!=PRIMARY_SHA:
        raise ValueError("Unexpected YOLO weight checksum")
    model=YOLO(str(weights))
    signal=json.loads((root/"pixel-audit.json").read_bytes())["image_change"]
    readers={cam:cv.VideoCapture(str(root/"panels"/f"{cam}.mp4")) for cam in CAMS}
    trackers={cam:MotionTracker(flow_guard) for cam in CAMS}
    memory={}
    passes=Counter()
    times=[]
    candidates={}
    t0=perf_counter()
    torch.cuda.reset_peak_memory_stats()
    try:
        for tick in range(COUNT):
            tick_started=perf_counter()
            for cam,reader in readers.items():
                ok,frame=reader.read()
                if not ok or (frame.shape[1],frame.shape[0])!=(W,H):
                    raise OSError(f"Invalid panel {cam} at {tick}")
                g=gray(frame)
                tracker=trackers[cam]
                tracker.expire(tick)
                change=signal[cam][tick]
                active_signal=change>=MOTION_AREA
                # A global video glitch may trigger inference, but must still
                # produce a matched displaced vehicle before allocating an ID.
                should_infer=(tick==0 or active_signal or tracker.has_recent_motion(tick)
                              or (tracker.active and tick%2==0))
                if should_infer:
                    boxes=pred(model,frame)
                    passes[cam]+=1
                    # Bootstrap the previous view only when search is triggered,
                    # so a first transition can be causal without static IDs.
                    if active_signal and not tracker.active and cam in memory and tracker.reference_t!=tick-1:
                        tracker.reference=pred(model,memory[cam][0])
                        tracker.reference_t=tick-1
                        passes[cam]+=1
                    before=memory[cam][1] if cam in memory else None
                    tracker.update(tick,boxes,before,g)
                memory[cam]=(frame,g)
            for pair in propose_current(trackers,tick):
                rows=candidates.setdefault(pair,[])
                rows.append(tick/2)
            times.append(1000*(perf_counter()-tick_started))
            if tick%400==0:
                print(f"replayed {tick}/{COUNT} ticks in {perf_counter()-t0:.1f}s",flush=True)
        for tracker in trackers.values():
            for episode in list(tracker.active.values()):
                tracker.close(episode,COUNT-1,"CLIP_END_UNKNOWN")
    finally:
        for reader in readers.values():
            reader.release()
    paired=[{"local_tracks":pair,"first_s":times[0],"last_s":times[-1],"support_ticks":len(times),
             "state":"CURRENT_MOTION_ASSOCIATION_CANDIDATE"} for pair,times in candidates.items()]
    out={
        "footage_ticks":COUNT,"fps":2,"detector_calls":dict(passes),"settings":{
            "weights_sha256":digest,"imgsz":960,"classes":SUPPORTED_CLASSES,"confidence":.25,"nms_iou":.60,
            "native_panel_size":[W,H],"quantize":16,"pixel_area_trigger_216x122":MOTION_AREA,
            "flow_guard":flow_guard,"cross_camera_shadow":True,"no_geometric_scope_available":True},
        "runtime":{"seconds":perf_counter()-t0,"gpu":torch.cuda.get_device_name(),
                   "torch_allocated_peak_mib":torch.cuda.max_memory_allocated()/2**20,
                   "tick_p50_ms":float(np.percentile(times,50)),"tick_p95_ms":float(np.percentile(times,95)),
                   "tick_p99_ms":float(np.percentile(times,99)),"torch":torch.__version__,"ultralytics":yolo_version},
        "tracks":{cam:trackers[cam].finished for cam in CAMS},
        "cross_camera_candidates":paired,
        "scope_events":[],"reason_scope_events_empty":"no physically justified boundary evidence",
    }
    output.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","weights","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--flow-guard",action="store_true")
    replay(**vars(p.parse_args()))
