"""Decode causal 2 Hz monitor frames and build pixel-only reading material."""
import argparse
from bisect import bisect_right
import json
from pathlib import Path
import re
import subprocess
import sys

import cv2 as cv
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent/"study-partial-count"))
from native import CAMS,SIZE,projection,save

COUNT=2461
FPS=2


def packet_indices(video):
    payload=subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_packets","-show_streams",
        "-show_entries","packet=pts_time:stream=width,height","-of","json",str(video)])
    info=json.loads(payload)
    timestamps=sorted(float(x["pts_time"]) for x in info["packets"])
    starts={}
    for tick in range(COUNT):
        t=tick/FPS
        idx=bisect_right(timestamps,t+1e-8)-1
        if idx<0 or t-timestamps[idx]>.04:
            raise ValueError(f"Source timestamp unavailable at {t}")
        starts[idx]=tick
    if len(starts)!=COUNT:
        raise ValueError("Duplicate monitor frame index")
    return info["streams"][0],timestamps,starts


def selection(starts):
    stride=round(np.median(np.diff(list(starts))))
    runs=[]
    latest={}
    for i in starts:
        remainder=i%stride
        prior=latest.get(remainder)
        if prior is not None and runs[prior][1]+stride==i:
            runs[prior][1]=i
        else:
            latest[remainder]=len(runs)
            runs.append([i,i])
    return "+".join(f"between(n,{a},{b})*eq(mod(n,{stride}),{a%stride})" for a,b in runs)


def change(a,b):
    delta=b.astype(np.int16)-a.astype(np.int16)
    delta=np.uint8(np.abs(delta-np.median(delta))>20)
    delta=cv.morphologyEx(delta,cv.MORPH_OPEN,np.ones((3,3),np.uint8))
    _,labels,stats,_=cv.connectedComponentsWithStats(delta)
    ids=[j for j,row in enumerate(stats) if j and 18<=row[cv.CC_STAT_AREA]<=3600]
    return int(sum(stats[i,cv.CC_STAT_AREA] for i in ids))


def group_cards(images,cols):
    empty=np.zeros_like(images[0])
    cards=images+[empty]*((-len(images))%cols)
    return np.vstack([np.hstack(cards[i:i+cols]) for i in range(0,len(cards),cols)])


def card(frame,tick,size):
    block=cv.resize(frame,size,interpolation=cv.INTER_AREA)
    block=cv.copyMakeBorder(block,14,0,0,0,cv.BORDER_CONSTANT,value=(22,27,29))
    cv.putText(block,f"{tick/2:06.1f}s",(3,10),cv.FONT_HERSHEY_SIMPLEX,.30,(236,240,239),1,cv.LINE_AA)
    return block


def run(video,monitor,out):
    out.mkdir(exist_ok=True,parents=True)
    for folder in ("panels","sheets"):
        (out/folder).mkdir(exist_ok=True)
    stream,stamps,started=packet_indices(video)
    w,h=stream["width"],stream["height"]
    mapping=projection(json.loads(monitor.read_bytes())["monitor_grid"]["grid_xy"],w,h)
    pipeline=f"select='{selection(started)}',hwdownload,format=p010le,showinfo,format=bgr24"
    command=["ffmpeg","-nostdin","-v","info","-hwaccel","cuda","-hwaccel_output_format","cuda",
             "-i",str(video),"-vf",pipeline,"-fps_mode","passthrough","-f","rawvideo","-pix_fmt","bgr24","pipe:1"]
    paths=[out/"panels"/f"{cam}.mp4" for cam in CAMS]
    writers=[cv.VideoWriter(str(path),cv.VideoWriter_fourcc(*"mp4v"),FPS,SIZE) for path in paths]
    if not all(x.isOpened() for x in writers):
        raise OSError("Could not open panel encoders")
    peaks={cam:[] for cam in CAMS}
    prev={}
    cards={cam:[] for cam in CAMS}
    log=out/"decode.log"
    try:
        with log.open("wb") as err,subprocess.Popen(command,stdout=subprocess.PIPE,stderr=err) as source:
            for frame_i,tick in started.items():
                raw=source.stdout.read(w*h*3)
                if len(raw)!=w*h*3:
                    raise OSError(f"Missing frame {tick}")
                image=np.frombuffer(raw,np.uint8).reshape(h,w,3)
                for cam,mat,writer in zip(CAMS,mapping,writers,strict=True):
                    panel=cv.warpPerspective(image,mat,SIZE,flags=cv.INTER_LINEAR)
                    writer.write(panel)
                    gray=cv.cvtColor(cv.resize(panel,(216,122),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
                    peaks[cam].append(change(prev[cam],gray) if cam in prev else 0)
                    prev[cam]=gray
                    cards[cam].append(card(panel,tick,(112,63)))
                    if len(cards[cam])==100 or tick==COUNT-1:
                        save(out/"sheets"/f"{cam}-{tick//100:02d}.png",group_cards(cards[cam],10))
                        cards[cam].clear()
            if source.wait():
                raise OSError("FFmpeg extraction failed")
    finally:
        for writer in writers:
            writer.release()
    pts=re.findall(r"pts_time:([0-9.eE+-]+)",log.read_text(encoding="utf-8",errors="replace"))
    if len(pts)!=COUNT or any(abs(float(s)-stamps[i])>.006 for s,i in zip(pts,started,strict=True)):
        raise ValueError("The decoded timestamps did not match requested video frames")
    (out/"pixel-audit.json").write_text(json.dumps({
        "source_size":[w,h],"panel_size":list(SIZE),"frames_per_camera":COUNT,
        "max_source_age_s":max(tick/2-stamps[i] for i,tick in started.items()),"image_change":peaks
    }),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("video","monitor","out"):
        p.add_argument(x,type=Path)
    run(**vars(p.parse_args()))
