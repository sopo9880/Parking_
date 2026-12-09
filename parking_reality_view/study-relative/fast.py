"""Actual YOLO probe comparing 10Hz and decimated 2Hz on the same native windows."""
import argparse
from collections import deque
import json
from pathlib import Path
import subprocess
from time import perf_counter

import cv2 as cv
import numpy as np
import torch

from detect82 import ARMS,load_model
from frames82 import INDICES,geometry,panel_quads
from relative import RULE,sha
from field import save


def camera_frames(video,start):
    p=RULE["fast_probe"]
    cmd=["ffmpeg","-nostdin","-v","error","-hwaccel","cuda","-hwaccel_output_format","cuda","-ss",str(start),
        "-i",str(video),"-t",str(p["seconds"]),"-map","0:v:0","-an","-sn","-dn","-vf",
        f"hwdownload,format=p010le,fps={p['cadence_hz']}:start_time=0,format=bgr24","-threads","2","-f","rawvideo","pipe:1"]
    length=1920*1080*3
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as runner:
        while frame:=runner.stdout.read(length):
            if len(frame)!=length:
                raise ValueError("Incomplete raw native frame")
            yield np.frombuffer(frame,np.uint8).reshape(1080,1920,3)
        if runner.wait():
            raise RuntimeError("Native CUDA decoding failed")


def median(values,width):
    window=deque(maxlen=width)
    out=[]
    for row in values:
        window.append(row)
        n=len(window)
        out.append(int(np.sort(window,axis=0)[(n-1)//2].sum()))
    return np.asarray(out)


def run(a):
    started=perf_counter()
    windows=json.loads(a.schedule.read_bytes())
    grid=np.asarray(json.loads(a.monitor.read_bytes())["monitor_grid"]["grid_xy"])
    pairs=[geometry(panel_quads(grid)[k])[:2] for k in INDICES]
    expected="5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5"
    if sha(a.weights)!=expected:
        raise RuntimeError("Frozen detector checksum mismatch")
    model=load_model(next(p for p in ARMS if p.name=="v8m"),a.weights)
    meta=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
          "-show_entries","stream=r_frame_rate,avg_frame_rate,width,height,duration","-of","json",str(a.video)]))["streams"][0]
    meta.pop("side_data_list",None)
    a.out.mkdir(parents=True,exist_ok=True)
    evidence=[]
    torch.cuda.reset_peak_memory_stats()
    for offset in windows:
        counts=[]
        queue=[]
        def predict(images):
            boxes=model.predict(images,imgsz=960,device="cuda",quantize=16,classes=[1,2,3,5,7],conf=.25,iou=.60,
                 agnostic_nms=False,max_det=150,verbose=False)
            raw=[sum(float(box[2]-box[0])*480/image.shape[1]*float(box[3]-box[1])*270/image.shape[0]>=8
                      for box in pred.boxes.xyxy.detach().cpu().tolist()) for pred,image in zip(boxes,images,strict=True)]
            counts.extend(np.asarray(raw).reshape(-1,3).tolist())
        for native in camera_frames(a.video,offset):
            queue.extend(cv.warpPerspective(native,M,size) for M,size in pairs)
            if len(queue)==12:
                predict(queue)
                queue=[]
        if queue:
            predict(queue)
        if len(counts)!=60 or not model.predictor.model.fp16:
            raise RuntimeError(f"Expected 60 samples with the frozen backend at {offset}s, got {len(counts)}")
        high=np.asarray(counts)
        low=high[::5]
        med10=median(high,41)
        med2=median(low,9)
        common=med10[::5]
        x=high.sum(axis=1)
        y=low.sum(axis=1)
        report={"frames_10hz":len(high),"frames_2hz":len(low),
            "raw_change_rate_10hz":np.count_nonzero(np.diff(x))/5.9,
            "raw_change_rate_2hz":np.count_nonzero(np.diff(y))/5.5,
            "raw_observed_levels_10hz":len(set(x)),"raw_observed_levels_2hz":len(set(y)),
            "extra_raw_levels_seen_at_10hz":len(set(x)-set(y)),
            "median_disagreement_on_common_ticks":int(np.count_nonzero(common!=med2)),
            "absolute_median_difference_common":float(np.abs(common-med2).mean()),
            "median_first_change_local_s_10hz":next((k/10 for k,v in enumerate(med10) if v!=med10[0]),None),
            "median_first_change_local_s_2hz":next((k/2 for k,v in enumerate(med2) if v!=med2[0]),None)}
        evidence.append({"offset":offset,"counts":counts,"summary":report})
        print(f"Native 10Hz probe {len(evidence)}/{len(windows)}",flush=True)
    torch.cuda.synchronize()
    save(a.out/"raw-local.json",evidence)
    save(a.out/"metrics.json",{"original_video":meta,"performed_windows":len(evidence),
        "total_10hz_monitor_ticks":sum(x["summary"]["frames_10hz"] for x in evidence),
        "native_weights_sha256":expected,"actual_fp16":bool(model.predictor.model.fp16),
        "elapsed_s":perf_counter()-started,"cuda_peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
        "windows_anonymous":[x["summary"] for x in evidence],
        "scope":"Public counts compare native 10 Hz inference and decimation from those same inferred frames. Archived 2 Hz was not used for this comparison. Output times are webcam sampling, not sensor refresh or physical changes.",
        "physical_accuracy_and_event_latency":None})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("video","monitor","weights","schedule","out"):
        p.add_argument(k,type=Path)
    run(p.parse_args())
