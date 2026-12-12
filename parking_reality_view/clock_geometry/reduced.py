"""Fixed lower-resolution control on public data only."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import os
import cv2 as cv
import numpy as np
import psutil

from base import OUT,read,sha,dump
from parking_detect import PARAMS, WEIGHT, SYSTEM, DEFAULT

REDUCED='reduced-boxes-local.json'


def execute(frames,weights):
    if sha(weights)!=WEIGHT:raise ValueError('Keep identical weights')
    originals=read('parking-detector.json')
    if originals['config']!=PARAMS:raise ValueError('Detector configuration mismatch')
    images=[]
    for c in range(1,10):
        for f in (frames/f'camera{c}').rglob('*.jpg'):
            date,h,m,s=f.stem.split('_')
            images.append((date,int(h)*60+int(m),c,f))
    images.sort()
    if len(images)!=originals['images']:raise ValueError('Photo list changed')
    os.environ.update(YOLO_CONFIG_DIR=str(OUT/'yolo'),YOLO_OFFLINE='true',HF_HUB_OFFLINE='1')
    import ultralytics
    import torch
    model=ultralytics.YOLO(str(weights))
    for i in range(4):
        model.predict(np.zeros((360,480,3),np.uint8),**PARAMS)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0=perf_counter()
    stream=sha256()
    collection=[]
    latency=[]
    for n,(date,m,c,f) in enumerate(images,1):
        raw=f.read_bytes()
        stream.update(str((date,m,c)).encode()+sha256(raw).digest())
        image=cv.imdecode(np.frombuffer(raw,np.uint8),cv.IMREAD_COLOR)
        small=cv.resize(image,(480,360),interpolation=cv.INTER_AREA)
        t=perf_counter()
        b=model.predict(small,**PARAMS)[0].boxes.data[:,:6].cpu().numpy().astype(float)
        latency.append(perf_counter()-t)
        b[:,:4]/=[480,360,480,360]
        collection.append(dict(cam=c,day=date,minute=m,boxes=b))
        if n%1000==0:print('public resolution control',n,'/',len(images),round(perf_counter()-t0,1),flush=True)
    elapsed=perf_counter()-t0
    assert stream.hexdigest()==originals['sha_inputs'] and model.predictor.model.fp16
    dump(REDUCED,collection)
    dump('reduced.json',dict(input_hash=stream.hexdigest(),images=len(collection),size=[480,360],
                detector_hash=WEIGHT,cached=sha(OUT/REDUCED),settings=PARAMS,secs=elapsed,
                peak_torch_MiB=torch.cuda.max_memory_allocated()/2**20,peak_RAM_MiB=psutil.Process().memory_info().peak_wset/2**20,
                prediction_ms=np.quantile(latency,[.5,.95,.99])*1000,images_s=len(collection)/elapsed,
                boxes=sum(len(r['boxes']) for r in collection)))
    print('same image list verified',len(collection),round(elapsed,2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--frames',type=Path,default=DEFAULT)
    p.add_argument('--weights',type=Path,default=SYSTEM/'yolov8m.pt')
    a=p.parse_args()
    execute(a.frames,a.weights)
