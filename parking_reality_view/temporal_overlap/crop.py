"""Exploratory post-selection ROI diagnostic. No vehicle state or counting changes."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment

from blind import WINDOW, hist, motion, pair, centers, predict
from transfer import ROOT, checksum, dump

TICKS=np.arange(6620,12301,5)
CAM=0
SRC=1
METHODS=['A','B','C','history_then_C']
SHA='5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5'


def proposals(boxes):
    data=np.load(ROOT/'local-only.npz')
    freq=np.array([hist(motion(boxes,t,CAM)) for t in range(10,5901,2)])
    history=np.array([hist(motion(boxes,int(t)-10,CAM)) for t in TICKS])
    frame=TICKS//5-1301
    assert np.all((frame+1301)*5==TICKS)
    result,_=predict(data['raw_fit'][:,[SRC,CAM]],data['raw_val'][frame,SRC],freq,{1:history})
    a,b,c=result[1][:,:3].T
    return np.stack([a,b,c,np.where(history.sum(1)>0,b,c)],axis=1)


def xy(win):
    x,y=WINDOW[win]
    return int(x*48),int(round(y*48.6))


def detect(weight,media,window):
    os.environ['YOLO_CONFIG_DIR']=str(ROOT/'yolo')
    os.environ['YOLO_OFFLINE']='true'
    import torch
    import ultralytics
    import psutil
    if checksum(weight)!=SHA:
        raise ValueError('Unexpected model hash')
    model=ultralytics.YOLO(str(weight))
    cap=cv.VideoCapture(str(media))
    if not cap.isOpened() or cap.get(cv.CAP_PROP_FPS)!=2:
        raise ValueError('Need 2 Hz panel')
    times={m:[] for m in ['full','A','B','C']}
    output={m:{} for m in times}

    def run(frame,size):
        pred=model.predict(frame,device=0,verbose=False,imgsz=size,conf=.25,iou=.60,
                           classes=[2,3,5,7],quantize=16)[0]
        return pred.boxes.data[:,:6].cpu().numpy().astype(float)

    for _ in range(4):
        run(np.zeros((486,864,3),np.uint8),960)
        run(np.zeros((146,288,3),np.uint8),320)
    torch.cuda.reset_peak_memory_stats()
    if not cap.set(cv.CAP_PROP_POS_FRAMES,1322):
        raise ValueError('Cannot seek')
    for j,t in enumerate(range(6610,12301,5)):
        ok,image=cap.read()
        if not ok or image.shape!=(486,864,3) or round(cap.get(cv.CAP_PROP_POS_FRAMES))!=t//5+1:
            raise ValueError('Frame mismatch')
        # Rotate execution order across frames, always batch 1, no temporal model.
        order=np.roll(list(times),j%4) if j>=2 else ['full']
        for m in order:
            x,y=(0,0) if m=='full' else xy(window[j-2,METHODS.index(m)])
            torch.cuda.synchronize()
            start=perf_counter()
            if m=='full':p=run(image,960)
            else:
                p=run(image[y:y+146,x:x+288].copy(),320)
                p[:,[0,2]]+=x
                p[:,[1,3]]+=y
            torch.cuda.synchronize()
            if j>=2:times[m].append((perf_counter()-start)*1000)
            output[m][t]=p
        if j%250==0:print('trial',j,flush=True)
    cap.release()
    timings={k:dict(n=len(v),mean_ms=np.mean(v),p50_ms=np.median(v),p95_ms=np.percentile(v,95)) for k,v in times.items()}
    dump('crop-local.json',output)
    return output,dict(device=torch.cuda.get_device_name(),torch=torch.__version__,
        ultralytics=ultralytics.__version__,fp16=bool(model.predictor.model.fp16),
        max_cuda_MiB=torch.cuda.max_memory_allocated()/2**20,
        max_process_MiB=psutil.Process().memory_info().peak_wset/2**20,
        measured=timings,weights_sha256=SHA)


def reference(a,b):
    indices=pair(a,b)
    selected=np.flatnonzero(indices>=0)
    displacement=centers(b)[selected]-centers(a)[indices[selected]]
    length=np.linalg.norm(displacement,axis=-1)
    widths=b[selected,2]-b[selected,0]
    return selected[(length>=.1*widths)&(length<=widths)&(widths>0)]


def overlap(boxes,other):
    ext=np.minimum(boxes[:,None,2:4],other[:,2:4])-np.maximum(boxes[:,None,:2],other[:,:2])
    return np.prod(np.maximum(ext,0),axis=-1)


def links(boxes,detections):
    area=lambda a:np.prod(a[:,2:4]-a[:,:2],axis=1)
    sect=overlap(boxes,detections)
    iou=sect/np.maximum(area(boxes)[:,None]+area(detections)-sect,1.e-6)
    ok=(iou>=.5)&(boxes[:,None,5]==detections[:,5])
    benefit=ok*(len(boxes)+1+iou)
    rows,cols=linear_sum_assignment(-benefit)
    linked=np.zeros(len(boxes),bool)
    linked[rows]=ok[rows,cols]
    return linked


def compare(ref,preds,window):
    result={}
    for idx,m in enumerate(METHODS):
        counts=dict(positions=0,center=0,cover90=0,matched=0,window_detections=0,
                    unmatched=0,active_frames=0,matched_frames=0)
        for j,t in enumerate(TICKS):
            k=m if idx<3 else ('B' if window[j,idx]==window[j,1] else 'C')
            x,y=xy(window[j,idx])
            box=ref[t]
            move=reference(ref[t-10],box)
            chosen=box[move]
            c=centers(chosen)
            inside=((c>=[x,y])&(c<[x+288,y+146])).all(1)
            ratio=overlap(chosen,np.array([[x,y,x+288,y+146]])).ravel()/np.maximum(
                np.prod(chosen[:,2:4]-chosen[:,:2],axis=1),1.e-6)
            det=preds[k][t]
            linked=links(box,det)
            counts['positions']+=len(move)
            counts['center']+=int(inside.sum())
            counts['cover90']+=int((ratio>=.9).sum())
            counts['matched']+=int(linked[move].sum())
            counts['window_detections']+=len(det)
            counts['unmatched']+=len(det)-int(linked.sum())
            counts['active_frames']+=int(bool(len(move)))
            counts['matched_frames']+=int(linked[move].any())
        result[m]=counts
    return result


def run(archive,weight,media):
    with (archive/'detections.jsonl').open() as f:boxes=dict(map(json.loads,f))
    win=proposals(boxes)
    np.save(ROOT/'roi-local.npy',win)
    digest=checksum(ROOT/'roi-local.npy')
    pred,perf=detect(weight,media,win)
    assert checksum(ROOT/'roi-local.npy')==digest
    perf['media_sha256']=checksum(media)
    stats=dict(resources=perf,decision_hash=digest,view='bottom_left__top_left',
               same_frame=compare(pred['full'],pred,win),
               archived=compare({t:np.asarray(view[CAM]).reshape(-1,6) for t,view in boxes.items()},pred,win))
    dump('crop.json',stats)
    print(perf['measured'],stats['same_frame'])


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('weight',type=Path)
    parser.add_argument('media',type=Path)
    args=parser.parse_args()
    run(args.archive,args.weight,args.media)
