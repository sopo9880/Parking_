"""Replay the original video with the frozen YOLOv8 segmentation checkpoint, before association."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import psutil
import torch

from reconstruct import TILE_NAMES, warp_tiles
from track import VIEWS, contact_proxy, video_frames


def build_packet(image, result, detect_index, hsv):
    box=result.boxes.xyxy[detect_index].cpu().numpy().astype(float)
    x1,y1,x2,y2=np.rint(box).astype(int)
    x1,x2=np.clip([x1,x2],0,image.shape[1])
    y1,y2=np.clip([y1,y2],0,image.shape[0])
    cos = result.masks.data[detect_index].cpu().numpy()>.5 if result.masks is not None else None
    poly=None
    if cos is not None:
        mask=cos.astype(np.uint8)
        polys,_=cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
        if polys:
            c=max(polys,key=cv.contourArea); poly=cv.approxPolyDP(c,2.1,True).reshape(-1,2).tolist()
    anchor=contact_proxy(cos,box,image.shape[:2])
    crop=hsv[y1:y2,x1:x2]
    if crop.size:
        local=(cos[y1:y2,x1:x2].astype(np.uint8)*255 if cos is not None else None)
        val=cv.calcHist([crop],[2],local,[8],[0,256]).ravel()
        hue=cv.calcHist([crop],[0,1],local,[8,2],[0,180,0,256]).ravel()
        feature=np.r_[val/max(float(val.sum()),1)*.42,hue/max(float(hue.sum()),1)*.58]
    else:feature=np.zeros(24)
    return {"box":np.round(box,2).tolist(),"contact":anchor,
            "confidence":round(float(result.boxes.conf[detect_index]),4),
            "class":int(result.boxes.cls[detect_index]),"polygon":poly,
            "appearance":np.round(feature,4).tolist()}


def frame_evidence(image):
    hsv=cv.cvtColor(image,cv.COLOR_BGR2HSV)
    glare=((hsv[:,:,2]>=236)&(hsv[:,:,1]<54)).astype(np.uint8)
    # Piecewise observation cue. The grid includes saturated paint and lights too.
    small=cv.resize(glare.astype(np.float32),(30,17),interpolation=cv.INTER_AREA)
    return hsv,np.rint(small*100).astype(int).ravel().tolist()


def infer(model, panels,device):
    results=model.predict(panels,device=device,imgsz=480,conf=.25,iou=.60,classes=[1,2,3,5,7],
                          retina_masks=True,quantize="fp16" if device=="cuda" else None,
                          verbose=False,batch=len(panels))
    return [pack_frame(m,r) for m,r in zip(panels,results)]


def pack_frame(img,det):
    hsv,glare=frame_evidence(img)
    return {"glare":glare,"detections":[build_packet(img,det,i,hsv)
                                      for i in range(len(det.boxes))]}


def run(args):
    from ultralytics import YOLO
    args.output.mkdir(parents=True,exist_ok=False)
    cv.setNumThreads(4)
    torch.set_num_threads(4)
    if args.device=="cuda":
        torch.cuda.reset_peak_memory_stats()
    start=perf_counter()
    model=YOLO(str(args.weights),task="segment")
    grid=np.asarray(json.loads(args.monitor.read_bytes())["monitor_grid"]["grid_xy"])
    ix=[TILE_NAMES.index(tile) for tile in VIEWS]
    batch=[]; counts={tile:0 for tile in VIEWS};n=0;lat=[];peak=0; first=perf_counter()
    proc=psutil.Process()

    with (args.output/"raw.jsonl").open("w",encoding="utf-8") as h:
        def flush():
            nonlocal n,peak
            tick=perf_counter()
            packets=infer(model,batch,args.device)
            lat.append((perf_counter()-tick)*1000/len(batch))
            for j,packet in enumerate(packets):
                tile=VIEWS[j%3]
                frame=n+j//3
                counts[tile]+=len(packet["detections"])
                row={"tile":tile,"frame":frame,**packet}
                h.write(json.dumps(row,separators=(",",":"))+"\n")
            n+=len(batch)//3
            peak=max(peak,proc.memory_info().rss/2**20)
            batch.clear()

        for frame in video_frames(args.video,1230.5,"cuda" if args.device=="cuda" else "cpu"):
            warped=warp_tiles(frame,grid)
            batch.extend(warped[i] for i in ix)
            if len(batch)>=30:
                flush()
                if n%300==0:
                    elapsed=perf_counter()-first
                    print(f"Detector evidence {n}/2461 | {elapsed:.1f}s | ETA {elapsed/n*(2461-n):.1f}s",flush=True)
        if batch:
            flush()
    assert n==2461, n
    stats={"detector":"YOLOv8n-seg, original panel frames, before ByteTrack","frames_per_camera":n,
           "packets":counts,"device":args.device,"elapsed_seconds":perf_counter()-start,
           "panel_inference_and_pack_ms_per_batch_amortized_p50_p95_p99":np.quantile(lat,[.50,.95,.99]).tolist(),
           "peak_sampled_process_rss_mib":peak}
    if args.device=="cuda":
        stats.update(gpu=torch.cuda.get_device_name(),allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                     reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    (args.output/"metrics.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
    print(json.dumps(stats),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("video","monitor","weights","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    os.environ["YOLO_OFFLINE"]="true"
    run(p.parse_args())
