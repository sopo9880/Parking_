"""Run a bounded local 10 FPS detector probe selected from observed graph gaps."""
import argparse
from bisect import bisect_left,bisect_right
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

import cv2 as cv
import numpy as np
import psutil

from run_field import CAMS,read,save,digest
from core import iou
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"study-partial-count"))
from native import projection,SIZE

WEIGHTS="5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5"


def choose(arm,max_windows=6):
    gaps=[]
    for track in arm["tracks"]:
        for (a,x),(b,y) in zip(track["path"],track["path"][1:]):
            if b-a<.39:
                continue
            width=max(15,x[2]-x[0],y[2]-y[0])
            span=float(np.linalg.norm(np.array(y[:2])-x[:2])/width)
            if span>=.08:
                gaps.append((b-a,span,a,b,track["camera"],x,y))
    chosen=[]
    for _,_,a,b,cam,x,y in sorted(gaps,key=lambda r:(-r[0],-r[1],r[2])):
        if any(abs(a-one["start"])<4 for one in chosen):
            continue
        ticks=range(round((a-.2)*10),round((b+.2)*10)+1)
        chosen.append({"start":a,"end":b,"camera":cam,"a":x,"b":y,"ticks":list(ticks)})
        if len(chosen)==max_windows:
            break
    return chosen


class Native:
    def __init__(self,video,monitor):
        payload=subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_packets",
            "-show_streams","-show_entries","packet=pts_time:stream=width,height,avg_frame_rate",
            "-of","json",str(video)])
        data=json.loads(payload)
        stream=data["streams"][0]
        self.w,self.h=stream["width"],stream["height"]
        self.fps=stream["avg_frame_rate"]
        self.pts=sorted(float(x["pts_time"]) for x in data["packets"])
        self.homographies=projection(read(monitor)["monitor_grid"]["grid_xy"],self.w,self.h)
        self.video=video

    def frames(self,ticks,log):
        requests={bisect_right(self.pts,tick/10+1e-8)-1:tick for tick in ticks}
        if len(requests)!=len(ticks) or min(requests)<0:
            raise ValueError("Ambiguous cached timing")
        start=max(0,math.floor(min(ticks)/10)-1)
        offset=bisect_left(self.pts,start)
        expression="+".join(f"eq(n,{i-offset})" for i in requests)
        cmd=["ffmpeg","-nostdin","-v","info","-copyts","-ss",str(start),
             "-hwaccel","cuda","-hwaccel_output_format","cuda","-i",str(self.video),"-an",
             "-filter_threads","2","-vf",f"select='{expression}',hwdownload,format=p010le,showinfo,format=bgr24",
             "-frames:v",str(len(ticks)),"-fps_mode","passthrough","-f","rawvideo","-pix_fmt","bgr24","pipe:1"]
        chunk=self.w*self.h*3
        with log.open("wb") as record,subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=record) as process:
            try:
                for index,tick in requests.items():
                    buf=process.stdout.read(chunk)
                    if len(buf)!=chunk:
                        raise OSError("Original probe clip ended before requested sample")
                    picture=np.frombuffer(buf,np.uint8).reshape(self.h,self.w,3)
                    yield tick,[cv.warpPerspective(picture,matrix,SIZE) for matrix in self.homographies]
                if process.wait():
                    raise OSError("Failed selected native extraction")
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        seen=[float(x) for x in re.findall(r"pts_time:([0-9.eE+-]+)",log.read_text(errors="replace"))]
        if len(seen)<len(requests) or any(abs(v-self.pts[i])>.006 for i,v in zip(requests,seen)):
            raise ValueError("Probe video frames differed from the expected PTS")


def experiment(inference,archive,video,monitor,weights,out):
    import torch
    from ultralytics import YOLO
    if digest(weights)!=WEIGHTS:
        raise ValueError("Unexpected YOLO weights")
    if read(inference.with_name("inference-seal.json"))["sha256"]!=digest(inference):
        raise ValueError("Unsealed source path")
    arm=read(inference)["fps"]["5"]["modes"]["temporal"]
    windows=choose(arm)
    if not windows:
        raise ValueError("No reproducible motion gaps to probe")
    cv.setNumThreads(2)
    out.mkdir(parents=True,exist_ok=False)
    save(out/"selected-local.json",windows)
    gray_cache=np.load(archive/"gray.npy",mmap_mode="r")
    rows={t:(i,data) for i,(t,data) in enumerate(json.loads(row) for row in
                                                    (archive/"detections.jsonl").read_text(encoding="utf-8").splitlines())}
    detector=YOLO(str(weights))
    native=Native(video,monitor)
    results=[]
    durations=[]
    max_gray=0.
    torch.cuda.reset_peak_memory_stats()
    event_start=perf_counter()
    for rank,window in enumerate(windows):
        camera=CAMS.index(window["camera"])
        total,matched,missing_return,archived_hits,archived_checks=0,0,0,0,0
        for tick,panels in native.frames(window["ticks"],out/f"decode-{rank}.log"):
            if tick in rows:
                i,data=rows[tick]
                low=cv.cvtColor(cv.resize(panels[camera],(216,122),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
                max_gray=max(max_gray,float(np.abs(low.astype(np.int16)-gray_cache[i,camera]).mean()))
                if max_gray>.05:
                    raise ValueError("Source crop no longer matches detector cache")
            start=perf_counter()
            inferred=detector.predict(panels,device=0,verbose=False,imgsz=960,conf=.25,iou=.60,
                                      classes=[2,3,5,7],quantize=16)[camera].boxes.data.cpu().numpy()
            torch.cuda.synchronize()
            durations.append((perf_counter()-start)*1000)
            t=tick/10
            if not window["start"]<t<window["end"]:
                continue
            fraction=(t-window["start"])/(window["end"]-window["start"])
            x,y=np.array(window["a"][:4]),np.array(window["b"][:4])
            # Hindsight diagnostic only; the endpoints never enter detector inference.
            box=x+fraction*(y-x)
            score=sorted([float(iou(row[:4],box)) for row in inferred],reverse=True)
            agrees=bool(score and score[0]>=.5 and (len(score)<2 or score[0]-score[1]>=.10))
            total+=1
            matched+=agrees
            if tick in rows:
                archived_checks+=1
                original=any(iou(np.asarray(row[:4]),box)>=.5 for row in rows[tick][1][camera])
                archived_hits+=original
                missing_return+=agrees and not original
        results.append({"interior_test_ticks":total,"extra_detector_box_consistent_with_both_endpoints":matched,
                        "existing_cached_ticks":archived_checks,"cached_hits":archived_hits,
                        "same_tick_new_detector_only":missing_return,"gap_s":window["end"]-window["start"]})
    elapsed=perf_counter()-event_start
    save(out/"metrics.json",{"windows":len(windows),"source_resolution":[native.w,native.h],
              "source_fps":native.fps,"decoded_test_ticks":len(durations),"archive_gray_mae_max":max_gray,
              "selection":"At most six nonadjacent moving gap windows, no history labels.",
              "endpoints_are_hindsight":True,"results":results,"detector_total_ms":sum(durations),
              "detector_p50_p95_p99_ms":np.percentile(durations,[50,95,99]).tolist(),"wall_s":elapsed,
              "detector_triple_panel_hz":1000/np.mean(durations),"gpu":torch.cuda.get_device_name(),
              "pytorch_peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
              "pytorch_peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20,
              "process_rss_after_mib":psutil.Process().memory_info().rss/2**20,
              "weights_sha256":WEIGHTS})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("inference","archive","video","monitor","weights","out"):
        cli.add_argument(k,type=Path)
    experiment(**vars(cli.parse_args()))
