"""Read only frame indices for exact-timestamp verification, never official positions."""
from pathlib import Path
from time import perf_counter
import re
import subprocess
import sys
import os
import cv2 as cv
import numpy as np
import psutil

from anchors import check_source, assignment, sealed, inputs, base, WEIGHTS
from frozen import read, save, sha, OUT, HERE
sys.path.insert(0,str(HERE.parent/'study-partial-count'))
from native import projection, SIZE

CACHE='exact-private.json'
PARAMS=dict(device=0,verbose=False,imgsz=960,conf=.25,iou=.60,classes=[2,3,5,7],quantize=16)


def decode(indices,pts):
    if not indices or sorted(set(indices))!=indices:
        raise ValueError('Strictly ordered frame numbers required')
    expr='+'.join(f'eq(n,{i})' for i in indices)
    chain=f"select='{expr}',hwdownload,format=p010le,showinfo,format=bgr24"
    args=['ffmpeg','-nostdin','-v','info','-hwaccel','cuda','-hwaccel_output_format','cuda',
          '-i',str(base.source()),'-map','0:v:0','-an','-sn','-dn','-vf',chain,
          '-fps_mode','passthrough','-f','rawvideo','-pix_fmt','bgr24','pipe:1']
    dest=OUT/'decode-private.log'
    with dest.open('wb') as log,subprocess.Popen(args,stdout=subprocess.PIPE,stderr=log) as pipe:
        try:
            n=1920*1080*3
            for i in indices:
                raw=pipe.stdout.read(n)
                if len(raw)!=n:raise OSError('Missing image')
                yield i,np.frombuffer(raw,np.uint8).reshape(1080,1920,3)
            if pipe.stdout.read(1) or pipe.wait():raise OSError('Unexpected sample, or decoder error')
        finally:
            if pipe.poll() is None:pipe.kill()
    text=dest.read_text('utf8',errors='replace')
    pairs=re.findall(r'n:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:',text)
    a,b=map(int,re.search(r'config in time_base:\s*(\d+)/(\d+)',text).groups())
    times=[int(p)*a/b for _,p in pairs]
    if [int(j) for j,_ in pairs]!=list(range(len(indices))) or any(
            abs(pts[i]-s)>1.e-6 for i,s in zip(indices,times,strict=True)):
        raise ValueError('Incorrect decoded PTS at original timebase')


def run(weights):
    model_data=sealed()
    schedule=read(OUT/'times-seal.json')
    if (schedule['parent']!=read(OUT/'anchors-seal.json')['sealed'] or
            schedule['indices']!=sha(OUT/'times-private.json')):
        raise ValueError('Unsealed schedules')
    stamps=check_source(video=True)
    frames=read(OUT/'times-private.json')
    if len(frames)!=schedule['frames'] or not all(type(n)==int and 0<=n<len(stamps) for n in frames):
        raise ValueError('Input must contain only source frame indices')
    if sha(weights)!=WEIGHTS or tuple(SIZE)!=(864,486):raise ValueError('Use original weights/panel dimensions')
    os.environ.update(YOLO_CONFIG_DIR=str(OUT/'yolo'),YOLO_OFFLINE='true',HF_HUB_OFFLINE='1')
    cv.setNumThreads(2)
    import torch
    import ultralytics
    model=ultralytics.YOLO(str(weights))
    matrices=projection(read(base.GRID)['monitor_grid']['grid_xy'],1920,1080)
    baseline=read(base.CACHE/'capture.json')
    if ultralytics.__version__!=baseline['ultralytics']:raise ValueError('Ultralytics changed')
    cache={int(np.searchsorted(stamps,r['t']/10+1e-8,side='right'))-1:r['by_camera_xyxy'] for r in inputs()}
    saved=[];elapsed=[]
    matched=common=same_counts=0
    torch.cuda.reset_peak_memory_stats()
    start=perf_counter()
    for i,img in decode(frames,stamps):
        panels=[cv.warpPerspective(img,h,SIZE) for h in matrices]
        if len(panels)!=3:raise ValueError('Need three full panels')
        t=perf_counter()
        results=model.predict(panels,**PARAMS)
        boxes=[r.boxes.data.cpu().numpy()[:,:6].round(3).tolist() for r in results]
        elapsed.append((perf_counter()-t)*1000)
        views={str(k):[[a/864,b/486,c/864,d/486] for a,b,c,d,*_ in det]
               for k,det in enumerate(boxes,1)}
        if i in cache:
            matched+=int(views==cache[i])
            same_counts+=int(all(len(det)==len(cache[i][k]) for k,det in views.items()))
            common+=1
        hits=assignment(model_data['anchors'],views)
        saved.append(dict(frame=i,pts=float(stamps[i]),boxes=views,hits=hits))
    wall=perf_counter()-start
    if not model.predictor.model.fp16:raise ValueError('FP16 required')
    save(OUT/CACHE,saved)
    proof=dict(sealed=sha(OUT/CACHE),program=sha(Path(__file__)),parent=schedule['parent'],
         timing=schedule['indices'],sha_weights=WEIGHTS,requested=len(frames),decoded=len(saved),
         panels=len(saved)*3,common=common,common_same_count=same_counts,common_same_boxes=matched,
         pts_matched=len(saved),params=PARAMS,fp16=True,ultralytics=ultralytics.__version__,
         torch=torch.__version__,cuda=torch.version.cuda,opencv=cv.__version__,
         detector_ms_cold=elapsed[0],subsequent_batch_ms_p50_p95_p99=np.percentile(elapsed[1:],[50,95,99]).tolist(),
         gpu=torch.cuda.get_device_name(),peak_torch_mib=torch.cuda.max_memory_allocated()/2**20,
         peak_ram_mib=psutil.Process().memory_info().peak_wset/2**20,decode_detect_wall_s=wall)
    save(OUT/'exact-seal.json',proof)
    print(proof)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    run(Path(os.environ.get('PARKING_WEIGHTS',Path.home()/'OneDrive/Desktop/parking_slot_engine/yolov8m.pt')))
