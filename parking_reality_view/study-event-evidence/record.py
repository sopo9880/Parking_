"""Extract native 30Hz motion and YOLO masks from unlabeled field clip windows."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter

import cv2 as cv
import numpy as np
import psutil
import torch
from ultralytics import YOLO

from frames82 import INDICES,panel_quads
from field import CAMS,save

RULE=json.loads(Path(__file__).with_name("protocol.json").read_bytes())
FPS=30


def frames(file,start,duration):
    cmd=["ffmpeg","-nostdin","-v","error","-hwaccel","cuda","-hwaccel_output_format","cuda","-ss",str(start),"-i",str(file),
        "-t",str(duration),"-map","0:v:0","-an","-sn","-dn","-vf",
        "hwdownload,format=p010le,fps=30:start_time=0,scale=960:540,format=bgr24","-threads","2","-f","rawvideo","pipe:1"]
    size=960*540*3
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
        while data:=proc.stdout.read(size):
            if len(data)!=size:
                raise OSError("Native sample ended mid-frame")
            yield np.frombuffer(data,np.uint8).reshape(540,960,3)
        if proc.wait():
            raise OSError("FFmpeg failed")


def schedule(a):
    edge=json.loads((a.delta/"field/fov-candidates.json").read_bytes())
    bins=json.loads((a.visual/"motion/bins.json").read_bytes())["10"]
    jobs=[{"start":max(0,q["tick"]//2-6),"anchor":q["tick"]/2,"camera":q["camera"],"source":"prior_edge","prior_direction":q["proposal"]} for q in edge]
    others=[]
    for idx in range(6):
        candidates=[(t*10+1,sum(x[2]+x[0] for x in b["signal_means"])) for t,b in enumerate(bins[:-1])
           if 200*idx<t*10<200*(idx+1) and all(abs((t*10+1)-j["start"])>18 for j in jobs+others)]
        start,_=sorted(candidates,key=lambda x:x[1])[int(len(candidates)*(.15 if idx%2==0 else .70))]
        others.append({"start":start,"anchor":start+6,"camera":None,"source":"no_prior_edge_candidate"})
    return jobs+others


class Flow:
    def __init__(self):
        self.prev=None
        self.hann=cv.createHanningWindow((120,66),cv.CV_32F)

    def step(self,g):
        tiny=cv.resize(g,(120,66),interpolation=cv.INTER_AREA)
        if self.prev is None:
            self.prev=tiny
            return [0.,0.,0.,0.]
        d=tiny.astype(np.int16)-self.prev.astype(np.int16)
        bright=float(np.median(d))
        delta=float(np.mean(np.abs(d-bright)>13))
        (dx,dy),quality=cv.phaseCorrelate(self.prev.astype(np.float32),tiny.astype(np.float32),self.hann)
        if quality>.2 and np.isfinite(dx+dy):
            jitter=float(np.hypot(dx,dy))
        else:
            dx=dy=jitter=0.
        flow=cv.calcOpticalFlowFarneback(self.prev,tiny,None,.5,2,11,2,5,1.1,0)
        flow-=np.array([dx,dy],np.float32)
        activity=float(np.mean(np.hypot(flow[5:-5,5:-5,0],flow[5:-5,5:-5,1])>.7))
        self.prev=tiny
        return [delta,activity,abs(bright),jitter]


def run(a):
    a.out.mkdir(parents=True,exist_ok=True)
    cv.setNumThreads(2)
    with a.weight.open("rb") as handle:
        digest=hashlib.file_digest(handle,"sha256").hexdigest()
    if digest!=RULE["seg_sha256"]:
        raise ValueError("Frozen detector digest mismatch")
    deck=schedule(a)
    save(a.out/"schedule-local.json",deck)
    grid=np.asarray(json.loads(a.monitor.read_bytes())["monitor_grid"]["grid_xy"])
    dst=np.float32([[-.02*480,-.05*270],[1.02*480,-.05*270],[1.02*480,1.02*270],[-.02*480,1.02*270]])
    matrix=[cv.getPerspectiveTransform(panel_quads(grid)[i].astype(np.float32),dst) for i in INDICES]
    model=YOLO(str(a.weight))
    meta=[]
    torch.cuda.reset_peak_memory_stats()
    for win,job in enumerate(deck):
        flow=[Flow() for _ in CAMS]
        images=[]
        samples=[]
        tracker=[]
        video=[]
        gris=[]
        vision_times=[]
        inference_times=[]
        def predict(items):
            start=perf_counter()
            pro=model.predict(items,device="cuda",quantize=16,imgsz=640,conf=.25,iou=.60,
                   classes=[2,3,5,7],retina_masks=False,verbose=False)
            for img,result in zip(items,pro,strict=True):
                rows=[]
                poly=result.masks.xy if result.masks is not None else []
                for px,box in zip(poly,result.boxes.data.detach().cpu().numpy(),strict=True):
                    if len(px)<3:
                        continue
                    cloud=np.zeros((135,240),np.uint8)
                    cv.fillPoly(cloud,[np.rint(px/2).astype(np.int32)],1)
                    small=cv.resize(img,(240,135),interpolation=cv.INTER_AREA)
                    tone=np.median(small[cloud>0],axis=0).tolist() if cloud.any() else [0,0,0]
                    rows.append({"box":box[:4].tolist(),"confidence":float(box[4]),"clazz":int(box[5]),
                      "polygon":np.rint(px/2).astype(int).tolist(),"tone":tone})
                tracker.append(rows)
            inference_times.append((perf_counter()-start)*1000)
        for native_t,im in enumerate(frames(a.video,job["start"],RULE["window"]["seconds"])):
            t0=perf_counter()
            panels=[cv.warpPerspective(im,h,(480,270)) for h in matrix]
            small=[cv.cvtColor(cv.resize(img,(240,135),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY) for img in panels]
            samples.append([f.step(g) for f,g in zip(flow,small,strict=True)])
            if native_t%3==0:
                images.extend(panels)
                gris.append(small)
            vision_times.append((perf_counter()-t0)*1000)
            if len(images)>=12:
                predict(images)
                images=[]
        if images:
            predict(images)
        if len(samples)!=360 or len(tracker)!=360 or not model.predictor.model.fp16:
            raise RuntimeError(f"Incomplete samples in clip {win}: {len(samples),len(tracker)}")
        np.savez_compressed(a.out/f"clip-{win:02}.npz",gray=np.asarray(gris,dtype=np.uint8),flow=np.asarray(samples,np.float32))
        save(a.out/f"clip-{win:02}.json",[tracker[j:j+3] for j in range(0,len(tracker),3)])
        meta.append({"native_ticks":len(samples),"mask_panel_calls":len(tracker),
            "visual_ms_p50_p95_p99":np.quantile(vision_times,[.5,.95,.99]).tolist(),
            "segmentation_ms_p50_p95_p99_per_batch":np.quantile(inference_times,[.5,.95,.99]).tolist(),
            "process_rss_mib":psutil.Process().memory_info().rss/2**20})
        print(f"Native evidence {win+1}/{len(deck)}",flush=True)
    save(a.out/"metrics.json",{"finite_clips":len(deck),"total_native_ticks":sum(x["native_ticks"] for x in meta),
       "total_mask_panel_calls":sum(x["mask_panel_calls"] for x in meta),"cuda_peak_mib":torch.cuda.max_memory_allocated()/2**20,
       "weight_sha256":digest,"clip_metrics_without_timestamps":meta,
       "native":"1920x1080 monitor source, 30 Hz resampled. Individual CCTV FPS and physical offsets unverified.",
       "scope":"Same 10 Hz segmentation records are decimated for cadence parity. 30 Hz motion-only flow is measured independently. Clip selection is offline; no future within a clip to validate the event."})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("video","monitor","weight","visual","delta","out"):
        p.add_argument(k,type=Path)
    run(p.parse_args())
