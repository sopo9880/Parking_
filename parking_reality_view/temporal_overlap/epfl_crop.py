"""Real EPFL car annotations are scored only after the selection and model outputs are sealed."""
from argparse import ArgumentParser
from collections import Counter
from io import BytesIO
from itertools import permutations
import json
import os
from pathlib import Path
from time import perf_counter
import zipfile

import cv2 as cv
import numpy as np

from blind import WINDOW, rectangle, hist, centers
from crop import links, overlap, SHA
from datasets import asset
from epfl import rare
from transfer import ROOT, Transfer, grid_change, mass_maps, dump, checksum

METHODS=['full','motion_prior','detector_prior','transfer']


def rect(index):
    if index==-1:return (0,0,360,288)
    x,y=WINDOW[index]
    return 20*int(x),round(28.8*y),120,86


def read(z,cam,i):
    return cv.imdecode(np.frombuffer(z.read(f'c{cam}/{i+1:08}.jpg'),np.uint8),cv.IMREAD_COLOR)


def infer(weight):
    os.environ['YOLO_OFFLINE']='true'
    os.environ['YOLO_CONFIG_DIR']=str(ROOT/'yolo')
    from ultralytics import YOLO
    if checksum(weight)!=SHA:raise ValueError('Weights changed')
    model=YOLO(str(weight))
    def predict(im,window):
        x,y,w,h=rect(window)
        frame=im[y:y+h,x:x+w].copy()
        r=model.predict(frame,device=0,imgsz=960 if window==-1 else 320,
                        quantize=16,conf=.25,iou=.6,classes=[2,3,5,7],verbose=False)[0]
        p=r.boxes.data.cpu().numpy().astype(float)
        p=p[p[:,5]==2]
        p[:,[0,2]]+=x
        p[:,[1,3]]+=y
        return p
    maps=[]
    history=[]
    with zipfile.ZipFile(asset('epfl-images.zip')) as z:
        for j in range(6):
            frames=np.array([cv.imdecode(np.frombuffer(z.read(f'c{j}/{i:08}.jpg'),np.uint8),
                                          cv.IMREAD_GRAYSCALE) for i in range(1,243)])
            ref=np.median(frames[:121],axis=0).astype(np.uint8)
            maps.append([grid_change(ref,f) for f in frames])
            hits=[centers(predict(read(z,j,t),-1))/[360,288] for t in range(121)]
            history.append(hist(np.concatenate(hits)))
        mass,energy=mass_maps(np.array(maps).transpose(1,0,2))
        selections={}
        for i,j in permutations(range(6),2):
            model_map=Transfer.fit(mass[:121,i],mass[:121,j],energy[:121,i])
            g=model_map.predict(mass[121:,i],energy[121:,i])
            prior=history[j]
            v=np.where((mass[121:,i].sum(1)>0)[:,None],g['transfer'],model_map.prior)
            selections[f'{i}-{j}']=np.column_stack([
                np.full(121,-1),rectangle(g['prior'],prior),
                np.full(121,rectangle(prior,prior)[0]),rectangle(v,prior)])
        dump('epfl-rois-local.json',selections)
        cache={}
        for j in range(6):
            for k in range(121):
                img=read(z,j,k+121)
                for i in range(6):
                    if i==j:continue
                    for idx in selections[f'{i}-{j}'][k]:
                        name=f'{j}:{k}:{idx}'
                        if name not in cache:cache[name]=predict(img,idx)
            print('finished',j,len(cache),flush=True)
    dump('epfl-detections-local.json',cache)
    dump('epfl-seal.json',dict(decisions=checksum(ROOT/'epfl-rois-local.json'),
            detections=checksum(ROOT/'epfl-detections-local.json'),unique_queries=len(cache)))


def evaluate():
    seal=json.loads((ROOT/'epfl-seal.json').read_bytes())
    assert checksum(ROOT/'epfl-rois-local.json')==seal['decisions']
    assert checksum(ROOT/'epfl-detections-local.json')==seal['detections']
    selections=json.loads((ROOT/'epfl-rois-local.json').read_bytes())
    cache=json.loads((ROOT/'epfl-detections-local.json').read_bytes())
    stats={m:Counter() for m in METHODS}
    pairwise={}
    with zipfile.ZipFile(asset('multiclass_ground_truth.zip')) as z:
        for j in range(6):
            boxes=[]
            for t in range(1,243):
                key=f'bounding_boxes_EPFL_cross/gt_files242_car/visible_frame/det_frame{t}_cam{j}.txt'
                boxes.append(np.loadtxt(BytesIO(z.read(key)),ndmin=2) if key in z.namelist() else np.empty((0,4)))
            for k,b in enumerate(boxes[121:]):
                unseen=rare(b,boxes[:121])
                annotated=np.column_stack([b,np.ones(len(b)),np.full(len(b),2)])
                for i in range(6):
                    if i==j:continue
                    pair=f'{i}-{j}'
                    if pair not in pairwise:pairwise[pair]={m:Counter() for m in METHODS}
                    for m,index in zip(METHODS,selections[pair][k],strict=True):
                        pred=np.array(cache[f'{j}:{k}:{index}']).reshape(-1,6)
                        hit=links(annotated,pred)
                        x,y,w,h=rect(index)
                        area=overlap(annotated,np.array([[x,y,x+w,y+h]])).ravel()
                        bound=area/np.prod(b[:,2:]-b[:,:2],axis=-1)
                        if np.any(hit&(bound<.5-1.e-5)):raise ValueError('Crop support mismatch')
                        r=dict(n=len(b),covered=int((bound>=.5).sum()),hit=int(hit.sum()),
                               proposals=len(pred),unmatched=int(len(pred)-hit.sum()),
                               rare=int(unseen.sum()),rare_hit=int(hit[unseen].sum()))
                        stats[m].update(r)
                        pairwise[pair][m].update(r)
    result=dict(seal=seal,totals=stats,pairs=pairwise)
    print(stats)
    return result


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('weight',type=Path)
    parser.add_argument('--score-only',action='store_true')
    args=parser.parse_args()
    start=perf_counter()
    if not args.score_only:infer(args.weight)
    result=evaluate()
    if not args.score_only:result['wall_s']=perf_counter()-start
    dump('epfl_crop.json',result)
