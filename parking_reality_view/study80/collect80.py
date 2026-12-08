"""Collect common-intrinsics and independent vehicle-landmark evidence locally."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import torch

from calibrate import read_at, values
from motion import read_tracks
from reconstruct import image_write
from track import VIEWS, FPS

PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_bytes())
WINDOWS = [("dev1", *PROTOCOL["dev"][0]), ("dev2", *PROTOCOL["dev"][1]),
           ("val1", *PROTOCOL["validation"][0]), ("val2", *PROTOCOL["validation"][1])]


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def median_camera(estimates):
    K = np.median([e["K"] for e in estimates],axis=0)
    up = np.mean([e["up"] for e in estimates],axis=0)
    return {"K":K.tolist(),"up":(up/np.linalg.norm(up)).tolist()}


def calibration(args):
    from geocalib import GeoCalib

    begin=perf_counter()
    if args.device=="cuda":
        torch.cuda.reset_peak_memory_stats()
    model=GeoCalib(str(args.weights)).to(args.device).eval()
    output={}
    for name in VIEWS:
        cap=cv.VideoCapture(str(args.tracks/f"{name}-raw.mp4"))
        try:
            dev = [r for w,a,b in WINDOWS[:2] for r in np.linspace(a,b,6)[1:-1]]
            images=[read_at(cap,round(t*FPS)) for t in dev]
        finally:
            cap.release()
        before=perf_counter()
        batch = torch.stack([torch.from_numpy(cv.cvtColor(im,cv.COLOR_BGR2RGB)).permute(2,0,1)
                             for im in images]).to(args.device).float()/255
        estimates=model.calibrate(batch,shared_intrinsics=True)
        cameras=values(estimates["camera"].K)
        gravities=values(estimates["gravity"].vec3d)
        robust=median_camera([{"K":k,"up":u} for k,u in zip(cameras,gravities)])
        independent={}
        for index,part in enumerate(batch.chunk(2)):
            estimate=model.calibrate(part,shared_intrinsics=True)
            k=values(estimate["camera"].K); u=values(estimate["gravity"].vec3d)
            independent[f"dev{index+1}"]=median_camera([{"K":x,"up":y} for x,y in zip(k,u)])
        output[name]={"C_shared_intrinsics":robust,"dev_disjoint_fits":independent,
                      "per_frame_fy":cameras[:,1,1].tolist(),
                      "per_frame_up":gravities.tolist(),"training_seconds_in_source":dev,
                      "elapsed_seconds":perf_counter()-before}
        print(f"Shared GeoCalib {name}: {output[name]['elapsed_seconds']:.1f}s",flush=True)
    metrics={"views":output,"elapsed_seconds":perf_counter()-begin,"device":args.device}
    if args.device=="cuda":
        metrics["allocated_mib"]=torch.cuda.max_memory_allocated()/2**20
        metrics["reserved_mib"]=torch.cuda.max_memory_reserved()/2**20
    dump(args.output/"shared.json",metrics)


def valid_proposals(records, a, b):
    result=[]
    for ident, items in records.items():
        possible=[r for r in items if a<=r["frame"]/FPS<b and r["contact"] is not None and r["class"] in (2,5,7)
                  and r["box"][2]-r["box"][0]>=22 and r["box"][3]-r["box"][1]>=20]
        if len(possible)<6:
            continue
        uv=np.array([r["contact"] for r in possible])
        span=np.linalg.norm(np.ptp(uv,axis=0))
        if span<11:
            continue
        # Displacement-based heading observation, confined to a continuous local neighborhood.
        for index in np.unique(np.rint(np.linspace(1,len(possible)-2,5)).astype(int)):
            row=possible[index]
            lower, upper=possible[max(index-2,0)],possible[min(index+2,len(possible)-1)]
            if upper["frame"]-lower["frame"]>6:
                continue
            chord=np.array(upper["contact"])-np.array(lower["contact"])
            if np.linalg.norm(chord)<3:
                continue
            result.append({**row,"heading_image":(chord/np.linalg.norm(chord)).tolist(),"span_px":float(span)})
    return result


def pose_candidates(args):
    from ultralytics import YOLO

    begin=perf_counter()
    if args.device=="cuda":
        torch.cuda.reset_peak_memory_stats()
    estimator = YOLO(str(args.weights),task="pose")
    segmenter = YOLO(str(args.segweights),task="segment") if args.segweights else None
    observations = read_tracks(args.tracks/"observations.jsonl")
    totals={}
    for tile in VIEWS:
        proposals=[(window,r) for window,a,b in WINDOWS
                   for r in valid_proposals(observations[tile],a,b)]
        proposals.sort(key=lambda pair:pair[1]["frame"])
        cap=cv.VideoCapture(str(args.tracks/f"{tile}-raw.mp4"))
        crops=[]; meta=[]
        last=-1
        try:
            for win,row in proposals:
                frame=row["frame"]
                if frame!=last:
                    panel=read_at(cap,frame)
                    last=frame
                box = np.array(row["box"])
                margin=(box[2:]-box[:2])*.13
                lo=np.maximum(np.floor(box[:2]-margin).astype(int),0)
                hi=np.minimum(np.ceil(box[2:]+margin).astype(int),[480,270])
                crop=panel[lo[1]:hi[1],lo[0]:hi[0]].copy()
                meta.append((win,row,lo,hi,panel))
                crops.append(crop)
        finally:
            cap.release()
        output=[]
        for offset in range(0,len(crops),16):
            pred=estimator.predict(crops[offset:offset+16],device=args.device,imgsz=320,conf=.20,
                                   verbose=False)
            companion = (segmenter.predict(crops[offset:offset+16],device=args.device,imgsz=320,conf=.18,
                                            classes=[2,5,7],retina_masks=True,verbose=False)
                         if segmenter else [None]*len(pred))
            for found,mask_result,(win,row,lo,hi,panel) in zip(pred,companion,meta[offset:offset+16]):
                selected=None
                if found.keypoints is not None and len(found.boxes):
                    xyxy=found.boxes.xyxy.cpu().numpy()+np.tile(lo,2)
                    ref=np.array(row["box"])
                    a=np.maximum(xyxy[:,:2],ref[:2]); b=np.minimum(xyxy[:,2:],ref[2:])
                    intersection=np.prod(np.maximum(b-a,0),axis=1)
                    union=np.prod(xyxy[:,2:]-xyxy[:,:2],axis=1)+np.prod(ref[2:]-ref[:2])-intersection
                    ratio=intersection/np.maximum(union,1)
                    j=int(np.argmax(ratio))
                    if ratio[j]>.35:
                        xy=found.keypoints.xy[j].cpu().numpy()+lo
                        conf=found.keypoints.conf[j].cpu().numpy()
                        selected=np.c_[xy,conf].tolist()
                polygon=None
                if mask_result is not None and mask_result.masks is not None:
                    coords = mask_result.boxes.xyxy.cpu().numpy()+np.tile(lo,2)
                    ref=np.array(row["box"])
                    a=np.maximum(coords[:,:2],ref[:2]); b=np.minimum(coords[:,2:],ref[2:])
                    intersection=np.prod(np.maximum(b-a,0),axis=1)
                    union=np.prod(coords[:,2:]-coords[:,:2],axis=1)+np.prod(ref[2:]-ref[:2])-intersection
                    match=intersection/np.maximum(union,1)
                    j=int(np.argmax(match))
                    if match[j]>=.42 and len(mask_result.masks.xy[j])>=3:
                        polygon=(mask_result.masks.xy[j]+lo).round(2).tolist()
                output.append({**row,"window":win,"points":selected,"observed_silhouette":polygon})
                if selected and sum(p[2]>=.35 for p in selected)>=6:
                    if not (args.output/f"{tile}-{win}.png").exists():
                        drawing=panel.copy()
                        box=np.rint(row["box"]).astype(int)
                        cv.rectangle(drawing,tuple(box[:2]),tuple(box[2:]),(224,194,73),1)
                        for i,(x,y,conf) in enumerate(selected):
                            if conf>=.35:
                                cv.circle(drawing,(int(x),int(y)),3,(99,223,133),-1)
                                cv.putText(drawing,str(i),(int(x)+3,int(y)-2),0,.35,(246,234,220),1)
                        image_write(args.output/f"{tile}-{win}.png",drawing)
        dump(args.output/f"{tile}.json",output)
        totals[tile]={"proposed":len(output),"matched_pose":sum(r["points"] is not None for r in output),
                      "wheel_candidates":sum(r["points"] is not None and sum(p[2]>=.35 for p in r["points"][:4])>=2
                                             for r in output)}
        print(tile,totals[tile],flush=True)
    result={"views":totals,"elapsed_seconds":perf_counter()-begin}
    if args.device=="cuda":
        result.update(allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    dump(args.output/"summary.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("calibration","pose"))
    for name in ("tracks","weights","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",choices=("cpu","cuda"), default="cuda")
    p.add_argument("--segweights",type=Path)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    cv.setNumThreads(4)
    torch.set_num_threads(4)
    os.environ["YOLO_OFFLINE"]="true"
    (calibration if a.action=="calibration" else pose_candidates)(a)
