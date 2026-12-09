"""Prepare local field crops, synthetic truth and public KITTI clips."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment

BASE=Path(__file__).resolve().parent.parent
SIZE=(864,486)
SMALL=(216,122)
CAMS=("top_left","bottom_left","bottom_right")
FIELD=(
    ("replay_bright_1",2,"bottom_left",10,794.0),
    ("replay_bright_2",2,"bottom_left",18,819.0),
    ("replay_distant",5,"top_left",11,916.0),
)


@dataclass
class Clip:
    name: str
    fps: float
    frames: list
    known: list


def down(gray):
    return cv.resize(gray,SMALL,interpolation=cv.INTER_AREA)


def read(path):
    return json.loads(path.read_bytes())


def box_iou(a,b):
    a=np.asarray(a)
    b=np.asarray(b)
    overlap = np.maximum(0,np.minimum(a[2:4],b[2:4])-np.maximum(a[:2],b[:2])).prod()
    return float(overlap/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-overlap))


def closest(box,boxes):
    if not len(boxes):
        return None
    scores=[box_iou(box,other) for other in boxes]
    best=int(np.argmax(scores))
    return best if scores[best]>=.5 else None


def field_cases(archive):
    gray=np.load(archive/"gray.npy",mmap_mode="r")
    with (archive/"detections.jsonl").open(encoding="utf-8") as fh:
        data=[json.loads(s) for s in fh]
    address={t: i for i,(t,_) in enumerate(data)}
    clips={}
    for name,fps,cam,identity,end in FIELD:
        camera=CAMS.index(cam)
        track=next(x for x in read(archive/f"{fps}fps_causal.json")["tracks"][cam] if x["id"]==identity)
        start=track["first_s"]
        seeds=track["path"][:2]
        span=np.arange(round((start-4)*10),round(end*10)+1,10//fps)
        frames=[]
        seed_indices={}
        for tenth in span:
            idx=address[int(tenth)]
            t=round(tenth/10,1)
            detections=np.asarray(data[idx][1][camera],np.float32).reshape(-1,6)
            frame=(t,detections,gray[idx,camera])
            frames.append(frame)
            for k,(s,b) in enumerate(seeds):
                if abs(t-s)<.001:
                    seed_indices[len(frames)-1]=closest(b,detections)
        if len(seed_indices)!=2 or None in seed_indices.values():
            raise ValueError(f"Seed archive inconsistent for {name}")
        clips[name]=(Clip(name,fps,frames,[{} for f in frames]),seed_indices)
    return clips


def label_boxes(clip):
    contact=[]
    for t,boxes,gray in clip.frames:
        canvas=cv.resize(gray,(648,366),interpolation=cv.INTER_LINEAR)
        canvas=cv.cvtColor(canvas,cv.COLOR_GRAY2BGR)
        for i,b in enumerate(boxes):
            l,top,r,d=np.rint(b[:4]*[.75,366/486,.75,366/486]).astype(int)
            if top>262:
                continue
            cv.rectangle(canvas,(l,top),(r,d),(40,214,240),1)
            cv.putText(canvas,str(i),(l,max(top+13,19)),0,.52,(255,235,70),1,cv.LINE_AA)
        cv.putText(canvas,f"{clip.name}  {t:g}s",(9,243),0,.69,(242,251,252),2,cv.LINE_AA)
        contact.append(canvas[:252])
    return contact


def show_field(archive,out):
    for name,(clip,seeds) in field_cases(archive).items():
        samples=label_boxes(clip)
        print(name,[(clip.frames[i][0],j) for i,j in seeds.items()])
        for start in range(0,len(samples),12):
            block=samples[start:start+12]
            block+= [np.zeros_like(block[0])]*(-len(block)%2)
            image=np.vstack([np.hstack(block[i:i+2]) for i in range(0,len(block),2)])
            cv.imwrite(str(out/f"{name}-{start}.jpg"),image)


def label_file(path):
    with ZipFile(path) as src:
        return {name.rsplit("/",1)[-1].split(".")[0]:src.read(name).decode().splitlines()
                for name in src.namelist() if name.endswith(".txt")}


def public_clips(root,model,variant):
    labels=label_file(root/"label.zip")
    from ultralytics import YOLO
    detector=YOLO(str(model))
    paths=sorted((root/"image_2").glob("*.png"))
    grouped={}
    for path in paths:
        seq,f=path.stem.split("-")
        grouped.setdefault(seq,[]).append((int(f),path))
    clips=[]
    for seq, images in grouped.items():
        lookup={}
        for line in labels[seq]:
            row=line.split()
            if row[2] in {"Car","Van","Truck","Tram"} and int(row[1])>=0:
                lookup.setdefault(int(row[0]),{})[int(row[1])]=np.array(row[6:10],float)
        frames, known = [], []
        for i,(frame,path) in enumerate(images):
            rgb=cv.imread(str(path),cv.IMREAD_COLOR)
            if rgb is None:
                raise OSError(path)
            h,w=rgb.shape[:2]
            picture=cv.resize(rgb,SIZE)
            if variant=="degraded":
                small=cv.resize(picture,(320,180),interpolation=cv.INTER_AREA)
                _,packed=cv.imencode(".jpg",small,[cv.IMWRITE_JPEG_QUALITY,45])
                picture=cv.resize(cv.imdecode(packed,cv.IMREAD_COLOR),SIZE)
            result=detector.predict(picture,device=0,verbose=False,imgsz=960,conf=.25,iou=.60,
                                    classes=[2,3,5,7],quantize=16)[0]
            boxes=result.boxes.data.cpu().numpy()[:,:6]
            frames.append((i*.6,boxes,down(cv.cvtColor(picture,cv.COLOR_BGR2GRAY))))
            known.append({k:b*np.array([864/w,486/h,864/w,486/h]) for k,b in lookup.get(frame,{}).items()})
        clips.append(Clip(f"KITTI-{seq}-{variant}",1/.6,frames,known))
    return clips


def public_targets(clip):
    """Use repository-independent labels for seeding and overlap assignment."""
    mapped=[]
    for (_,boxes,_), truth in zip(clip.frames,clip.known,strict=True):
        ids=list(truth)
        if not ids or not len(boxes):
            mapped.append({})
            continue
        iou=np.array([[box_iou(truth[k],b) for b in boxes] for k in ids])
        mapped.append({ids[i]:int(j) for i,j in zip(*linear_sum_assignment(-iou)) if iou[i,j]>=.5})
    ids=sorted(set().union(*(set(row) for row in clip.known)))
    for k in ids:
        for i in range(1,len(clip.frames)-2):
            if k not in mapped[i-1] or k not in mapped[i]:
                continue
            earlier, later = clip.known[i-1][k],clip.known[i][k]
            delta=np.linalg.norm((later[:2]+later[2:4]-earlier[:2]-earlier[2:4])/2)
            if delta < max(8,.10*(later[2]-later[0])):
                continue
            if sum(k in x for x in clip.known[i+1:]) < 2:
                continue
            yield ({i-1:mapped[i-1][k],i:mapped[i][k]}, k, mapped)
            break


if __name__=="__main__":
    show_field(Path(sys.argv[1]),Path(sys.argv[2]))
