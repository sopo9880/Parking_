
"""Recover frozen paths and compute appearance from only selected original frames."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

import cv2 as cv
import numpy as np

from geometry import Coordinates, vehicle_flow

HERE=Path(__file__).resolve().parent
sys.path.insert(0,os.environ.get("PARKING_FROZEN_ENGINE",str(HERE.parent/"study-causal-auto")))
import run
sys.path.insert(0,str(HERE.parent/"study-moving-count"))
from survey import CAMS, SIZE, projection


def load_paths(archive,baseline,out):
    paths={}
    upstream=run.snapshot

    def capture(cam,item,reason,mask,t,get_gray):
        paths[f"{cam}:{item['id']}"]=item["path"].copy()
        return upstream(cam,item,reason,mask,t,get_gray)

    run.snapshot=capture
    try:
        run.replay(archive,out,2,None)
    finally:
        run.snapshot=upstream
    original, traced=(run.read(folder/"replay.json") for folder in (baseline,out))
    if run.digest(baseline/"replay.json")!=run.read(baseline/"seal.json")["replay_sha256"]:
        raise ValueError("Frozen inference seal mismatch")
    if any(original[k]!=traced[k] for k in ("manager","config")):
        raise ValueError("Path recovery changed the frozen replay")
    return paths


def requested(paths,audit):
    # Recover only common lifetime windows from previously audited pairs.
    overlapping=[]
    for entry in audit["pairs"]:
        a,b=entry["tracks"]
        left,right=paths[a],paths[b]
        if max(left[0][0],right[0][0])<=min(left[-1][0],right[-1][0]):
            overlapping.append((a,b))
    sequential=[(pair["from"],pair["to"]) for pair in audit["sequential"]]
    intervals=defaultdict(set)
    for key in {k for pair in overlapping for k in pair}:
        path=paths[key]
        intervals[key].add("whole")
    for older,newer in sequential:
        intervals[older].add("end")
        intervals[newer].add("start")
    requests=defaultdict(list)
    for k, roles in sorted(intervals.items()):
        path=paths[k]
        for role in sorted(roles):
            indices={"start":[0,1,2],"end":[len(path)-3,len(path)-2,len(path)-1],
                     "whole":[0,len(path)//2,len(path)-1]}[role]
            for i in sorted(set(max(0,min(j,len(path)-1)) for j in indices)):
                sec,box=path[i]
                requests[round(10*sec)].append((k,role,box))
    return overlapping,sequential,requests


def frame_selector(indices):
    if len(indices)==1:
        return f"eq(n,{indices[0]})"
    mid=len(indices)//2
    return f"if(lt(n,{indices[mid]}),{frame_selector(indices[:mid])},{frame_selector(indices[mid:])})"


def source_timing(video,ticks):
    command=["ffprobe","-v","error","-select_streams","v:0","-show_packets","-show_streams",
             "-show_entries","packet=pts_time:stream=width,height","-of","json",str(video)]
    info=json.loads(subprocess.check_output(command))
    timestamps=sorted(float(packet["pts_time"]) for packet in info["packets"])
    indices={bisect_right(timestamps,t/10+1e-8)-1:t for t in sorted(ticks)}
    age=[t/10-timestamps[i] for i,t in indices.items() if i>=0]
    if -1 in indices or len(indices)!=len(ticks) or not 0<=max(age)<.04:
        raise ValueError("Cached source timestamps could not be located")
    stream=info["streams"][0]
    return (stream["width"],stream["height"]),indices,[timestamps[i] for i in indices]


def histogram(values,bins):
    counts=np.bincount(values.ravel(),minlength=bins)
    return (counts/counts.sum()).tolist()


def edge_profile(img):
    patch=cv.resize(img,(48,32),interpolation=cv.INTER_AREA)
    gx=cv.Sobel(patch,cv.CV_32F,1,0)
    gy=cv.Sobel(patch,cv.CV_32F,0,1)
    mag,angle=cv.cartToPolar(gx,gy,angleInDegrees=True)
    bins=np.minimum((angle%180/22.5).astype(int),7)
    grid=[]
    for row in np.array_split(np.arange(32),2):
        for col in np.array_split(np.arange(48),2):
            block=np.ix_(row,col)
            hist=np.bincount(bins[block].ravel(),weights=mag[block].ravel(),minlength=8)
            grid.extend((hist/(hist.sum() or 1)/4).tolist())
    return grid


def visibility(box,others,transform):
    rect=np.asarray(box[:4])
    fitted=transform.bounds(rect)
    if fitted is None:
        return "outside"
    original=max((rect[2]-rect[0])*(rect[3]-rect[1]),1.)
    if min(fitted[2]-fitted[0],fitted[3]-fitted[1])<12:
        return "small"
    if (rect[:2]<=2).any() or (rect[2:]>=np.subtract(transform.target,2)).any():
        return "truncated"
    for neighbor in others:
        overlap=np.maximum(0,np.minimum(rect[2:],neighbor[2:4])-np.maximum(rect[:2],neighbor[:2])).prod()
        if .30<=overlap/original<.83:
            return "overlap_risk"
    return "usable"


def features(panel,gray,box,neighbors,color_geom,gray_geom):
    quality=visibility(box,neighbors,color_geom)
    color=color_geom.crop(panel,box[:4],.12)
    mono=gray_geom.crop(gray,box[:4],.12)
    if color is None or mono is None or min(mono.shape)<3:
        return quality,None
    hsv=cv.cvtColor(color,cv.COLOR_BGR2HSV)
    hue=cv.cvtColor(color,cv.COLOR_BGR2LAB)
    return quality,{"gray":histogram(mono//16,16),
                   "color":(np.array(histogram(hsv[:,:,1]//32,8)).tolist()
                            +histogram(hue[:,:,1]//16,16)+histogram(hue[:,:,2]//16,16)),
                   "shape":edge_profile(cv.cvtColor(color,cv.COLOR_BGR2GRAY))}


def collect(args):
    started=perf_counter()
    audit=run.read(args.audit)
    if len(audit["sequential"])!=50:
        raise ValueError("Expected the frozen 50 sequential candidates")
    paths=load_paths(args.archive,args.baseline,args.out/"path-check")
    overlapping,sequential,requests=requested(paths,audit)
    gray=np.load(args.archive/"gray.npy",mmap_mode="r")
    rows=[json.loads(line) for line in (args.archive/"detections.jsonl").read_text(encoding="utf-8").splitlines()]
    by_tick={tick:i for i,(tick,_) in enumerate(rows)}
    source_size,indices,pts=source_timing(args.video,requests)
    color_geom=Coordinates(SIZE,SIZE)
    gray_geom=Coordinates(SIZE,gray.shape[-2:][::-1])
    mats=projection(run.read(args.monitor)["monitor_grid"]["grid_xy"],*source_size)
    filter_path=args.out/"select.ffscript"
    filter_path.write_text(f"select='{frame_selector(list(indices))}',hwdownload,format=p010le,showinfo,format=bgr24",encoding="ascii")
    cmd=["ffmpeg","-nostdin","-v","info","-hwaccel","cuda","-hwaccel_output_format","cuda",
         "-i",str(args.video),"-an","-vf",filter_path.read_text(encoding="ascii"),"-fps_mode","passthrough",
         "-f","rawvideo","-pix_fmt","bgr24","pipe:1"]
    profiles=defaultdict(lambda:defaultdict(list))
    quality=Counter()
    gray_error=[]
    w,h=source_size
    with (args.out/"decode-local.log").open("wb") as log:
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=log) as source:
            try:
                for tick in indices.values():
                    raw=source.stdout.read(w*h*3)
                    if len(raw)!=w*h*3:
                        raise ValueError(f"Original frame read failed at {tick}")
                    image=np.frombuffer(raw,np.uint8).reshape(h,w,3)
                    idx=by_tick[tick]
                    panels={}
                    for key,role,box in requests[tick]:
                        cam=CAMS.index(key.split(":")[0])
                        if cam not in panels:
                            panel=cv.warpPerspective(image,mats[cam],SIZE)
                            panels[cam]=panel
                            derived=cv.cvtColor(cv.resize(panel,gray_geom.target,interpolation=cv.INTER_AREA),
                                                 cv.COLOR_BGR2GRAY)
                            gray_error.append(float(np.abs(derived.astype(float)-gray[idx,cam]).mean()))
                        label,featureset=features(panels[cam],gray[idx,cam],box,rows[idx][1][cam],color_geom,gray_geom)
                        quality[label]+=1
                        profiles[key][role].append({"t":tick/10,"quality":label,"features":featureset})
                if source.wait():
                    raise ValueError("FFmpeg failed after frame extraction")
            finally:
                if source.poll() is None:
                    source.kill()
    decoded=[float(x) for x in re.findall(r"pts_time:([0-9.eE+-]+)",(args.out/"decode-local.log").read_text(errors="replace"))]
    if len(decoded)!=len(pts) or any(abs(a-b)>.006 for a,b in zip(decoded,pts)):
        raise ValueError("Decoded original timestamps disagree with cache")
    if max(gray_error)>1:
        raise ValueError("Original projection does not reproduce the frozen gray cache")
    flow_stats=Counter()
    for key in profiles:
        c=CAMS.index(key.split(":")[0])
        for (a,box),(b,other) in zip(paths[key][:3],paths[key][1:3]):
            if not 0<b-a<=.51:
                continue
            observed=vehicle_flow(gray[by_tick[round(a*10)],c],gray[by_tick[round(b*10)],c],box[:4],gray_geom)
            flow_stats["pairs"]+=1
            if observed is not None:
                flow_stats["with_reliable_points"]+=1
                expected=gray_geom.points(np.asarray(other[:2])-box[:2])
                if np.dot(expected,observed)>0:
                    flow_stats["positive_box_agreement"]+=1
    run.atomic_write(args.out/"features-local.json",
        {"paths":paths,"overlap":overlapping,"sequential":sequential,"profiles":profiles,
         "metrics":{"selected_original_frames":len(indices),"selected_panel_frames":len(gray_error),
                    "gray_mae_max":max(gray_error),"source_size":source_size,"quality_by_role":dict(quality),
                    "flow":dict(flow_stats),"prepare_s":perf_counter()-started,
                    "cache_id":run.digest(args.archive/"detections.jsonl"),
                    "audit_id":run.digest(args.audit),"baseline_id":run.digest(args.baseline/"replay.json")}})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","baseline","audit","monitor","video","out"):
        cli.add_argument(name,type=Path)
    collect(cli.parse_args())
