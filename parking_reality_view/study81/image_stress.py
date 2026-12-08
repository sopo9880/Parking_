"""Paint controlled occluders in real panel frames and rerun the detector."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter

import cv2 as cv
import numpy as np

from calibrate import read_at
from collect81 import pack_frame
from lifecycle import iou
from pipeline import jsonlines,load,save
from reconstruct import caption,image_write
from stress import process
from track import VIEWS


def case(model,cap,base,item,tile,graph,structure,out):
    from ultralytics.trackers.byte_tracker import BYTETracker
    gap=round(2*item["gap_s"]);start=item["frame"];prefix=10
    clean=[];altered=[];targets=[]
    for j in range(start-prefix,start+gap+5):
        original=read_at(cap,j);painted=original.copy()
        target=next((r["box"] for r in base[j]["rows"] if str(r["id"])==item["reference_id"]),None)
        targets.append(target)
        if start<=j<start+gap and target:
            x,y,u,v=np.rint(target).astype(int)
            cv.rectangle(painted,(max(0,x-3),max(0,y-3)),(min(479,u+3),min(269,v+3)),(96,91,87),-1)
        clean.append(original);altered.append(painted)
    output=[]
    config=SimpleNamespace(track_high_thresh=.34,track_low_thresh=.25,new_track_thresh=.34,
                           track_buffer=4,match_thresh=.80,fuse_score=True)
    for name,array in zip(("original_sample","pixel_occlusion"),(clean,altered)):
        tracker=BYTETracker(config);stream=[];packets=[]
        for i in range(0,len(array),10):
            batch=array[i:i+10]
            predictions=model.predict(batch,device="cuda",imgsz=480,conf=.25,iou=.6,classes=[1,2,3,5,7],
                                      retina_masks=True,quantize="fp16",verbose=False)
            for image,pred in zip(batch,predictions):
                packet=pack_frame(image,pred);packets.append(packet)
                tr=tracker.update(pred.boxes.cpu().numpy(),image)
                stream.append([{**packet["detections"][int(r[-1])],"id":str(int(r[4]))} for r in tr
                               if int(r[-1])<len(packet["detections"])])
        found,events,_=process("F",stream,graph,structure,[x["glare"] for x in packets])
        def hits(rows):
            return sum(max((iou(targets[j],r["box"]) for r in rows[j]),default=0)>=.40
                       for j in range(prefix,prefix+gap) if targets[j])
        output.append({"name":name,"frames":gap,"raw_proxy_hits":hits([x["detections"] for x in packets]),
                       "observed_proxy_hits":hits([x["observed"] for x in found]),
                       "inferred_proxy_hits":hits([x["estimated"] for x in found]),
                       "F_exit_events":sum(e.get("to")=="EXITED" for e in events)})
    if item["gap_s"]==2:
        image_write(out/f"{tile}-{item['motion_from_prefix']}.png",np.hstack(
            (caption(clean[prefix+1],"Original panel sample"),caption(altered[prefix+1],"Mask before detector"))))
    return {k:item[k] for k in ("gap_s","frame","motion_from_prefix","reference_id")}|{"results":output}


def run(a):
    from ultralytics import YOLO

    start=perf_counter();a.output.mkdir(parents=True,exist_ok=False)
    model=YOLO(str(a.weights),task="segment")
    stress=load(a.stress/"real-detection-dropout.json")
    report={}
    for tile in VIEWS:
        stage=a.lifecycle/tile
        base=list(jsonlines(stage/"enhanced-input.jsonl"))
        graph=load(stage/"graph.json")
        with np.load(stage/"structure.npz",allow_pickle=False) as f:structure=f["structure"]
        cap=cv.VideoCapture(str(a.r79/"tracks"/f"{tile}-raw.mp4"))
        try:
            items=[]
            for motion in ("parked","moving"):
                for gap in (2,8):
                    found=[x for x in stress[tile] if x["gap_s"]==gap and x["motion_from_prefix"]==motion]
                    if found:items.append(case(model,cap,base,found[0],tile,graph,structure,a.output))
            report[tile]=items
        finally:
            cap.release()
        print(f"{tile} | {len(items)} pixel occlusion cases",flush=True)
    save(a.output/"metrics.json",{"views":report,"seconds":perf_counter()-start,
         "reference":"Original detector boxes are localization proxies. Frame pixels were modified before inference."})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("r79","lifecycle","stress","weights","output"):p.add_argument(k,type=Path)
    os.environ["YOLO_OFFLINE"]="true"
    run(p.parse_args())
