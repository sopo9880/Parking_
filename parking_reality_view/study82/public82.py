"""Evaluate vehicle boxes on public KITTI clean and controlled degraded images."""
import argparse
from dataclasses import replace
from pathlib import Path
import zipfile
from collections import defaultdict

import cv2 as cv
import numpy as np
import torch

from detect82 import Arm, checkpoint, infer, iou, load_model, tiles
from frames82 import image_read,save
from restore82 import NeuralRestore,resize

GROUP={"Car","Van","Truck","Tram"}
TEST_STEMS={f"{i:06}" for i in range(100,124)}


def annotations(data,stem):
    lines=data.read(f"training/label_2/{stem}.txt").decode("ascii").splitlines()
    truth=[]
    ignore=[]
    for line in lines:
        label,trunc,occ,_,*vals=line.split()
        box=list(map(float,vals[:4]))
        if label in GROUP and float(trunc)<.8:
            truth.append((box,int(occ),float(trunc)))
        elif label in GROUP|{"DontCare","Misc"}:
            ignore.append(box)
    return truth,ignore


def area(b):
    return max(0,b[2]-b[0])*max(0,b[3]-b[1])


def ioa(a,b):
    overlap=(max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1])))
    return overlap/max(area(a),1)


def ranked(records,threshold):
    state=set()
    rows=list(sorted(((d["score"],idx,d["box"]) for idx,(_,_,pred) in enumerate(records) for d in pred),reverse=True))
    results=[]
    for conf,idx,box in rows:
        truth,ignore,_=records[idx]
        scores=[(iou(box,g[0]),key) for key,g in enumerate(truth)]
        best=next(((v,k) for v,k in sorted(scores,reverse=True) if (idx,k) not in state),None)
        if best and best[0]>=threshold:
            label=(idx,best[1])
            state.add(label)
            results.append((conf,True,False,label))
        elif any(v>=threshold for v,_ in scores):
            results.append((conf,False,True,None))
        elif not any(ioa(box,g)>.50 for g in ignore):
            results.append((conf,False,False,None))
    return results


def metrics(records):
    n=sum(len(g) for g,_,_ in records)
    AP=[]
    for threshold in np.linspace(.5,.95,10):
        r=ranked(records,float(threshold))
        hit=np.cumsum([x[1] for x in r])
        q=hit/np.arange(1,len(hit)+1)
        AP.append(float(np.mean([max(q[hit/max(n,1)>=k],default=0) for k in np.linspace(0,1,101)])))
    scores=[x for x in ranked(records,.5) if x[0]>=.25]
    true=sum(x[1] for x in scores)
    matched={x[3] for x in scores if x[3] is not None}
    buckets=defaultdict(lambda:[0,0])
    for i,(truth,_,_) in enumerate(records):
        for j,(box,occ,trunc) in enumerate(truth):
            height=box[3]-box[1]
            tests=["height<40" if height<40 else "height>=40","occluded" if occ>0 else "unoccluded",
                   "truncated" if trunc>.15 else "mostly_inside"]
            for kind in tests:
                buckets[kind][0]+=1
                buckets[kind][1]+=(i,j) in matched
    return {"images":len(records),"truth_boxes":n,"TP":true,"FN":n-true,"FP":len(scores)-true,
            "duplicates_subset":sum(x[2] for x in scores),"precision":true/max(len(scores),1),
            "recall":true/max(n,1),"AP50":AP[0],"AP50_95":float(np.mean(AP)),
            "recall_buckets_truth_matches":dict(buckets)}


def degradation(image):
    h,w=image.shape[:2]
    small=cv.resize(cv.GaussianBlur(image,(5,5),1.1),(w//4,h//4),interpolation=cv.INTER_AREA)
    small=np.clip(small.astype(np.float32)*.80+9,0,255).astype(np.uint8)
    _,buf=cv.imencode(".jpg",small,[cv.IMWRITE_JPEG_QUALITY,50])
    return cv.imdecode(buf,cv.IMREAD_COLOR)


def psnr(x,y):
    return float(cv.PSNR(x,y))


def main(a):
    a.output.mkdir(parents=True,exist_ok=True)
    files=sorted(p for p in a.images.glob("*.png") if p.stem in TEST_STEMS)
    if {p.stem for p in files}!=TEST_STEMS:
        raise ValueError(f"Expected all 24 public test images, found {len(files)}")
    plans=[
        ("clean_n",Arm("clean",imgsz=960),"clean"),
        ("low_n",Arm("low",imgsz=960),"low"),
        ("bicubic4",Arm("bicubic4",imgsz=960),"bicubic"),
        ("lanczos4",Arm("lanczos4",imgsz=960),"lanczos"),
        ("esr2",Arm("esr2",imgsz=960),"esr2"),
        ("esr4",Arm("esr4",imgsz=960),"esr4"),
        ("swin4",Arm("swin4",imgsz=960),"swin4"),
        ("sahi",Arm("sahi",imgsz=640,tiles=2,overlap=.25,merge="greedy"),"low"),
        ("esr2_sahi",Arm("esr2_sahi",imgsz=640,tiles=2,overlap=.25,merge="greedy"),"esr2"),
        ("v8m",Arm("v8m",model="yolov8m",imgsz=960),"low"),
        ("v26m",Arm("v26m",model="yolo26m-seg",imgsz=960),"low"),
        ("rtdetr",Arm("rtdetr",model="rtdetr-l",imgsz=640),"low"),
    ]
    if a.adapted:
        plans.extend([("base_n_640",Arm("base_n_640",imgsz=640),"low"),
                      ("adapted_n_640",Arm("adapted_n_640",imgsz=640),"low")])
    neural={"esr2":"RealESRGAN_x2plus.pth","esr4":"RealESRGAN_x4plus.pth","swin4":"SwinIR_x4.pth"}
    with zipfile.ZipFile(a.labels) as data:
        frozen=[(f,image_read(f),annotations(data,f.stem)) for f in files]
    all_metrics={}
    for name,base,kind in plans:
        weight=a.adapted if name=="adapted_n_640" else checkpoint(a,base.model)
        model=load_model(base,weight)
        net=NeuralRestore(a.weights/neural[kind]) if kind in neural else None
        records=[]
        restoration=[]
        arm=replace(base,conf=.01)
        for f,clean,(truth,ignore) in frozen:
            low=degradation(clean)
            if kind=="clean":
                image=clean
            elif kind=="low":
                image=low
            elif kind in neural:
                image=net(low)
            else:
                image=resize(low,4,cv.INTER_CUBIC if kind=="bicubic" else cv.INTER_LANCZOS4)
            detections=infer(model,arm,[image])[0]
            if arm.tiles:
                detections=tiles(model,arm,image,detections)
            h,w=image.shape[:2]
            factor=np.array([clean.shape[1]/w,clean.shape[0]/h]*2)
            detections=[{**d,"box":(np.asarray(d["box"])*factor).tolist()} for d in detections]
            records.append((truth,ignore,detections))
            restored=cv.resize(image,(clean.shape[1],clean.shape[0]),interpolation=cv.INTER_CUBIC)
            restoration.append(psnr(restored,clean))
        measured=metrics(records)
        measured["PSNR_known_clean_mean_dB"]=float(np.mean(restoration)) if kind!="clean" else None
        all_metrics[name]=measured
        print(f"Public {name} | P={measured['precision']:.3f} R={measured['recall']:.3f} AP50={measured['AP50']:.3f}",flush=True)
        save(a.output/"metrics.json",{"dataset":"KITTI public labeled training partition, frames 100–123 held out here",
             "scope":"Vehicle-vs-background class-agnostic AP on selected images, not official KITTI leaderboard",
             "degradation":"blur, 4x area downsample, low contrast and JPEG50","models":all_metrics})
        del model,net
        torch.cuda.empty_cache()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("images","labels","weights","legacy","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--adapted",type=Path)
    main(p.parse_args())
