"""Dense 2Hz vehicle silhouettes and stable-background visibility evidence."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import psutil
import torch
from ultralytics import YOLO

from frames82 import INDICES,geometry,native_frames,panel_quads
from field import CAMS,save

RULE=json.loads(Path(__file__).with_name("protocol.json").read_bytes())
CFG=RULE["masks"]
W,H=RULE["video"]["normalized_size"]


def predictor(weight):
    with weight.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    if digest!="a7cd8f929e1903d78a12a48efecab430209f18dc46cb96c3599a5980c63c423c":
        raise ValueError("Unexpected segmentation weight")
    return YOLO(str(weight)),digest


def yolo(model,images):
    result=model.predict(images,imgsz=CFG["width"],conf=CFG["confidence"],iou=CFG["iou"],classes=CFG["vehicle_classes"],
                        retina_masks=False,device="cuda",quantize=16,verbose=False)
    for im,r in zip(images,result,strict=True):
        layer=np.zeros((H,W),np.uint8)
        if r.masks is not None:
            height,width=im.shape[:2]
            for mask in r.masks.xy:
                poly=np.rint(mask*[W/width,H/height]).astype(np.int32)
                if len(poly)>2:
                    cv.fillPoly(layer,[poly],1)
        yield layer.astype(bool)


def components(mask):
    n,_,stats,_=cv.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
    areas=stats[1:,cv.CC_STAT_AREA][:n-1]
    return int(areas[areas>=CFG["component_pixels"]].sum())


def signed(plus,minus):
    if max(plus,minus)<CFG["component_pixels"]:
        return None
    ratio=CFG["direction_gain_ratio"]
    if plus>ratio*minus:
        return 1
    if minus>ratio*plus:
        return -1
    return None


class Evidence:
    def __init__(self):
        self.recent=deque(maxlen=CFG["endpoint_frames"])
        self.background=np.zeros((H,W),np.float32)
        self.hits=np.zeros((H,W),np.uint16)
        self.reference=None

    def step(self,t,frame,mask):
        gray=cv.cvtColor(cv.resize(frame,(W,H),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY).astype(np.float32)
        self.recent.append((gray,mask))
        result=None
        if not t%20:
            stable=np.mean([x[1] for x in self.recent],axis=0)>.5
            color=np.median([x[0] for x in self.recent],axis=0)
            if self.reference is not None:
                earlier,prior_color=self.reference
                plus=stable&~earlier
                minus=earlier&~stable
                mature=self.hits>=CFG["background_min_absent_frames"]
                now_floor=np.abs(color-self.background)<=CFG["background_gray_tolerance"]
                old_floor=np.abs(prior_color-self.background)<=CFG["background_gray_tolerance"]
                nplus,nminus=components(plus),components(minus)
                gp=components(plus&mature&old_floor&~now_floor)
                gm=components(minus&mature&now_floor&~old_floor)
                signed_d=signed(nplus,nminus)
                signed_e=signed(gp,gm)
                kept=CFG["evidence_keep_fraction"]
                if signed_e==1 and gp<kept*nplus or signed_e==-1 and gm<kept*nminus:
                    signed_e=None
                result={"gain_pixels":nplus,"loss_pixels":nminus,"background_confirmed_gain_pixels":gp,
                    "background_confirmed_loss_pixels":gm,"D":signed_d,"E":signed_e,
                    "D_active":max(nplus,nminus)>=CFG["component_pixels"],"E_active":max(gp,gm)>=CFG["component_pixels"]}
            self.reference=stable,color
        visible=~mask
        first=visible&(self.hits==0)
        self.background[first]=gray[first]
        update=visible&~first
        self.background[update]=.98*self.background[update]+.02*gray[update]
        self.hits[visible]+=1
        return result


def run(a):
    cv.setNumThreads(2)
    a.out.mkdir(parents=True,exist_ok=True)
    grid=np.asarray(json.loads(a.monitor.read_bytes())["monitor_grid"]["grid_xy"])
    transforms=[geometry(panel_quads(grid)[k])[:2] for k in INDICES]
    model,digest=predictor(a.weights)
    camera=[Evidence() for _ in CAMS]
    t=0
    intervals=[]
    elapsed=[]
    resources=[]
    torch.cuda.reset_peak_memory_stats()
    start=perf_counter()
    queue=[]
    def process(images):
        nonlocal t
        began=perf_counter()
        masks=list(yolo(model,images))
        for j in range(0,len(images),3):
            result=[cam.step(t,images[j+i],masks[j+i]) for i,cam in enumerate(camera)]
            if t and not t%20:
                intervals.append({"tick_2hz":t,"camera":result})
            t+=1
        elapsed.append((perf_counter()-began)*1000)
        if t and t%600==0:
            resources.append(psutil.Process().memory_info().rss/2**20)
            print(f"Vehicle masks {t}/2461",flush=True)
    for frame in native_frames(a.video):
        queue.extend(cv.warpPerspective(frame,M,size) for M,size in transforms)
        if len(queue)==12:
            process(queue)
            queue=[]
    if queue:
        process(queue)
    if t!=2461 or not model.predictor.model.fp16:
        raise ValueError("Incomplete native segmentation replay")
    save(a.out/"intervals.json",intervals)
    save(a.out/"metrics.json",{"ticks":t,"panels_inferred":t*3,"elapsed_seconds":perf_counter()-start,
        "latency_p50_p95_p99_ms_per_batch":np.quantile(elapsed,[.5,.95,.99]).tolist(),
        "weights_sha256":digest,"max_cuda_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
        "max_sampled_rss_mib":max(resources,default=None),"detector":"YOLOv8n-seg vehicle silhouettes. No box count or identity is used by D/E.",
        "scope":"Endpoints measured with current and prior pixels only; learned background is conditional evidence, not an independent truth."})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("video","monitor","weights","out"):
        p.add_argument(k,type=Path)
    run(p.parse_args())
