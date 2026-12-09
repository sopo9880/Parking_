"""Wall-clock 2 Hz, current three panels only, actual local RTX inference."""
import argparse
from contextlib import closing
from pathlib import Path
from time import perf_counter, sleep

import cv2 as cv
import numpy as np
import psutil
import torch

from batch86 import RULE
from detect82 import ARMS, load_model, monitor_state
from frames82 import INDICES, geometry, native_frames, panel_quads, save
from observe83 import checksum,load


def run(a):
    if checksum(a.weight)!=RULE["weight_sha256"]:
        raise ValueError("Detector checksum mismatch")
    quads=[panel_quads(np.asarray(load(a.monitor)["monitor_grid"]["grid_xy"]))[i] for i in INDICES]
    transform=[geometry(q)[:2] for q in quads]
    model=load_model(next(z for z in ARMS if z.name=="v8m"),a.weight)
    lat=[]
    rss=[]
    gpu=[]
    missed=0
    with closing(native_frames(a.video)) as source:
        first=next(source)
        def predict(image):
            frames=[cv.warpPerspective(image,M,d) for M,d in transform]
            return model.predict(frames,imgsz=960,device="cuda",quantize=16,classes=RULE["classes"],conf=.25,iou=.60,
                                 agnostic_nms=False,max_det=150,verbose=False)
        predict(first)
        if not model.predictor.model.fp16:
            raise ValueError("Expected FP16")
        torch.cuda.reset_peak_memory_stats()
        then=perf_counter()
        for i in range(a.ticks):
            due=then+.5*i
            sleep(max(0.,due-perf_counter()))
            got=predict(next(source))
            torch.cuda.synchronize()
            if len(got)!=3:
                raise ValueError("Expected current-frame panel batch")
            elapsed=perf_counter()-due
            lat.append(elapsed*1000)
            missed+=elapsed>.5
            if i%10==0:
                gpu.append(monitor_state())
                rss.append(psutil.Process().memory_info().rss/2**20)
    save(a.out,{"ticks":a.ticks,"cadence_hz":2,"deadline_ms":500,"deadline_misses":missed,
        "deadline_to_inference_complete_ms_p50_p95_p99":np.quantile(lat,[.5,.95,.99]).tolist(),
        "cuda_peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,"sampled_rss_mib_max":max(rss),
        "sampled_gpu_utilization_percent_and_device_vram_mib":gpu,
        "scope":"RTX local replay pacing with current three panels. Starts after warmup; FFmpeg decode may buffer source bytes; no detector waits for future timestamps."})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("video","monitor","weight","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--ticks",type=int,default=40)
    run(p.parse_args())
