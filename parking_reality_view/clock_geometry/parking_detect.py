"""Read unlabelled full frames only. A local temporal cache with no human ROIs."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import psutil

from base import OUT, dump, sha

WEIGHT = '5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5'
FEATURES = 'parking-boxes-local.json'
SYSTEM = Path.home()/'OneDrive'/'Desktop'/'parking_slot_engine'
DEFAULT = SYSTEM/'user_data'/'datasets'/'metapklot_cnr'/'upstream_full'/'CNRPark-EXT'
PARAMS = dict(imgsz=960, conf=.25, iou=.6, classes=[2,3,5,7], device=0, quantize=16,
              batch=1, verbose=False, save=False)


def execute(frames, weights):
    if sha(weights)!=WEIGHT:
        raise ValueError('Use the frozen YOLOv8m weights')
    listed=[]
    for cam in range(1,10):
        for f in sorted((frames/f'camera{cam}').rglob('*.jpg')):
            day, h, m, s = f.stem.split('_')
            if int(s)!=0:
                raise ValueError('Non-nominal filename precision')
            listed.append((day, int(h)*60+int(m), cam, f))
    listed.sort()
    if len(listed)!=4073 or len({a[0] for a in listed})!=23:
        raise ValueError('Expected the same original MetaPKLot/CNRPark-EXT set')
    if len({a[:3] for a in listed})!=len(listed):
        raise ValueError('Duplicated camera/time')
    os.environ['YOLO_CONFIG_DIR']=str(OUT/'yolo')
    os.environ['YOLO_OFFLINE']='true'
    os.environ['HF_HUB_OFFLINE']='1'
    import torch
    import ultralytics
    model=ultralytics.YOLO(str(weights))
    for _ in range(4):
        model.predict(np.zeros((750,1000,3), np.uint8), **PARAMS)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    lat=[]; items=[]; source=sha256()
    dims={}
    start=perf_counter()
    for i, (day, minute, cam, f) in enumerate(listed):
        raw=f.read_bytes()
        source.update(str((day,minute,cam)).encode() + sha256(raw).digest())
        image=cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
        h,w=image.shape[:2]
        dims[f'{w}x{h}']=dims.get(f'{w}x{h}',0)+1
        tick=perf_counter()
        result=model.predict(image, **PARAMS)[0]
        boxes=result.boxes.data[:,:6].cpu().numpy().astype(float)
        lat.append(perf_counter()-tick)
        boxes[:,:4]/=[w,h,w,h]
        items.append(dict(day=day,minute=minute,cam=cam,boxes=boxes))
        if (i+1)%600==0:
            print('local GPU',i+1,'/',len(listed),round(perf_counter()-start,1),flush=True)
    elapsed=perf_counter()-start
    fp16=bool(model.predictor.model.fp16)
    if not fp16:
        raise RuntimeError('Expected FP16 model')
    dump(FEATURES,items)
    info=dict(sha_weights=WEIGHT, sha_inputs=source.hexdigest(), sha_cache=sha(OUT/FEATURES),
              images=len(items), shapes=dims, config=PARAMS, fp16=fp16,
              classes={str(c):model.names[c] for c in PARAMS['classes']},
              software={'opencv':cv.__version__,'ultralytics':ultralytics.__version__,'torch':torch.__version__},
              gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
              vram_peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
              vram_peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
              working_set_peak_MiB=psutil.Process().memory_info().peak_wset/2**20,
              seconds=elapsed,images_s=len(items)/elapsed,
              predict_and_copy_ms=np.quantile(lat,[.5,.95,.99])*1000,boxes=sum(len(a['boxes']) for a in items))
    print(info,flush=True)
    dump('parking-detector.json',info)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--frames',type=Path,default=DEFAULT)
    parser.add_argument('--weights',type=Path,default=SYSTEM/'yolov8m.pt')
    args=parser.parse_args()
    execute(args.frames, args.weights)
