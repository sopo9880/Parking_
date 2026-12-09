"""Share one native 10 Hz detection stream across frozen replay arms."""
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

RULE=json.loads(Path(__file__).with_name("protocol.json").read_bytes())


def save(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def frames(video):
    cmd=["ffmpeg","-nostdin","-v","error","-hwaccel","cuda","-hwaccel_output_format","cuda","-i",str(video),
        "-map","0:v:0","-an","-sn","-dn","-vf","hwdownload,format=p010le,fps=10:start_time=0,scale=960:540,format=bgr24",
        "-threads","2","-f","rawvideo","pipe:1"]
    size=960*540*3
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
        try:
            for _ in range(RULE["ticks_10hz_inclusive"]):
                raw=proc.stdout.read(size)
                if len(raw)!=size:
                    raise RuntimeError("Incomplete native replay")
                yield np.frombuffer(raw,np.uint8).reshape(540,960,3)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def signature(result,img):
    data=result.boxes.data.detach().cpu().numpy()
    contours=result.masks.xy if result.masks is not None else []
    small=cv.resize(img,(240,135),interpolation=cv.INTER_AREA)
    rows=[]
    for polygon,box in zip(contours,data,strict=True):
        if len(polygon)<3:
            continue
        vertices=np.rint(polygon/2).astype(np.int32)
        zone=np.zeros((135,240),np.uint8)
        cv.fillPoly(zone,[vertices],1)
        colors=small[zone>0]
        if not len(colors):
            continue
        rows.append({"box":box[:4].tolist(),"confidence":float(box[4]),"clazz":int(box[5]),
                     "polygon":vertices.tolist(),"tone":np.median(colors,axis=0).tolist()})
    return rows,cv.cvtColor(small,cv.COLOR_BGR2GRAY)


def nuisance(now,ref,win):
    a=cv.resize(now,(120,66),interpolation=cv.INTER_AREA).astype(np.float32)
    if ref is None:
        return False,a
    luma=abs(float(np.median(a-ref)))
    (x,y),r=cv.phaseCorrelate(ref.copy(),a.copy(),win)
    displacement=np.hypot(x,y) if r>.2 and np.isfinite(x+y) else 0.
    return bool(luma>10 or displacement>1.5),a


def run(a):
    cfg=RULE["detector"]
    if sha(a.weight)!=cfg["sha256"]:
        raise ValueError("Detector SHA mismatch")
    a.out.mkdir(parents=True,exist_ok=True)
    model=YOLO(str(a.weight))
    grid=np.asarray(json.loads(a.monitor.read_bytes())["monitor_grid"]["grid_xy"])
    target=np.float32([[-.02*480,-.05*270],[1.02*480,-.05*270],[1.02*480,1.02*270],[-.02*480,1.02*270]])
    h=[cv.getPerspectiveTransform(panel_quads(grid)[k].astype(np.float32),target) for k in INDICES]
    pixels=np.lib.format.open_memmap(a.out/"grays.npy",mode="w+",dtype=np.uint8,
        shape=(RULE["ticks_10hz_inclusive"],3,135,240))
    lags=[]
    rss=[]
    prev=[None]*3
    hann=cv.createHanningWindow((120,66),cv.CV_32F)
    cv.setNumThreads(2)
    start=perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with (a.out/"detect.jsonl").open("w",encoding="utf-8") as sink:
        for tick,frame in enumerate(frames(a.video)):
            t=perf_counter()
            views=[cv.warpPerspective(frame,g,(480,270)) for g in h]
            result=model.predict(views,device="cuda",imgsz=cfg["image_size"],quantize=cfg["precision"],
                 conf=cfg["confidence"],iou=cfg["iou"],classes=cfg["classes"],retina_masks=False,verbose=False)
            if len(result)!=3 or not model.predictor.model.fp16:
                raise RuntimeError("Detector effective settings differ")
            observations=[]
            obscured=[]
            for i,(im,r) in enumerate(zip(views,result,strict=True)):
                rows,gray=signature(r,im)
                pixels[tick,i]=gray
                obsc,past=nuisance(gray,prev[i],hann)
                prev[i]=past
                observations.append(rows)
                obscured.append(obsc)
            sink.write(json.dumps({"tick":tick,"observations":observations,"obscured":obscured},separators=(",",":"))+"\n")
            lags.append((perf_counter()-t)*1000)
            if tick%1000==0:
                rss.append(psutil.Process().memory_info().rss/2**20)
                print(f"Historical shared detector {tick}/{RULE['ticks_10hz_inclusive']-1} | {perf_counter()-start:.0f}s",flush=True)
    pixels.flush()
    if len(lags)!=RULE["ticks_10hz_inclusive"]:
        raise ValueError("Missing original display ticks")
    save(a.out/"metrics.json",{"monitor_ticks":len(lags),"panel_predictions":3*len(lags),
        "elapsed_seconds":perf_counter()-start,"predict_and_post_ms_p50_p95_p99":np.quantile(lags,[.5,.95,.99]).tolist(),
        "maximum_sampled_rss_mib":max(rss),"cuda_peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
        "detector":cfg,"sealed_detection_sha256":sha(a.out/"detect.jsonl"),
        "notes":"Each model call contains only the three current panels. The same observations are downsampled for 2 and 5 Hz."})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("video","monitor","weight","out"):
        parser.add_argument(k,type=Path)
    run(parser.parse_args())
