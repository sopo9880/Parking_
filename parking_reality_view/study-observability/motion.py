"""Native label-free 10 Hz visual replay and a same-frame 2 Hz comparison."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
from time import perf_counter

import cv2 as cv
import numpy as np
import psutil

from frames82 import INDICES,panel_quads
from field import CAMS,save

RULE=json.loads(Path(__file__).with_name("protocol.json").read_bytes())
M=RULE["motion"]
W,H=RULE["video"]["normalized_size"]
FPS=RULE["video"]["analysis_hz"]
LAST=RULE["video"]["last_tick_10hz"]


def capture(path):
    args=["ffmpeg","-nostdin","-v","error","-hwaccel","cuda","-hwaccel_output_format","cuda","-i",str(path),
          "-t","1230.5","-map","0:v:0","-an","-sn","-dn","-vf",
          "hwdownload,format=p010le,fps=10:start_time=0,scale=960:540,format=bgr24",
          "-threads","2","-f","rawvideo","pipe:1"]
    length=960*540*3
    with subprocess.Popen(args,stdout=subprocess.PIPE) as p:
        try:
            for _ in range(LAST+1):
                data=p.stdout.read(length)
                if len(data)!=length:
                    raise OSError("Incomplete native frame")
                yield np.frombuffer(data,np.uint8).reshape(540,960,3)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()


class Motion:
    def __init__(self,frequency):
        self.hz=frequency
        self.prev=None
        self.prev_small=None
        self.prev_bright=None
        self.background=cv.createBackgroundSubtractorMOG2(history=frequency*15,varThreshold=24,detectShadows=False)
        self.window=cv.createHanningWindow((120,66),cv.CV_32F)

    def step(self,image,t):
        gray=cv.cvtColor(image,cv.COLOR_BGR2GRAY)
        tiny=cv.resize(gray,(120,66),interpolation=cv.INTER_AREA)
        cast=tiny.astype(np.float32)
        bright=(np.max(image,axis=2)-np.min(image,axis=2)<=30)&(gray>=225)
        if self.prev is None:
            self.prev=gray
            self.prev_small=tiny
            self.prev_bright=bright
            self.background.apply(gray)
            return None
        src=self.prev_small.astype(np.float32)
        (dx,dy),align=cv.phaseCorrelate(src,cast.copy(),self.window)
        change=gray.astype(np.int16)-self.prev.astype(np.int16)
        inner=change[8:-8,8:-8]
        luma=float(np.median(inner))
        diff=np.abs(inner-luma)
        repeat=float(np.mean(diff))<M["repeat_mae"]
        amount=float(np.mean(diff>=M["diff_gray"]))
        bright_difference=float(np.mean(self.prev_bright!=bright))
        shift=float(np.hypot(dx,dy)*2) if align>.23 and np.isfinite(dx+dy) else 0.
        unstable=(abs(luma)>M["light_shift"] or bright_difference>M["neutral_bright_fraction"] or shift>M["jitter_pixels"])
        cleaned=np.uint8(np.clip(gray.astype(np.int16)-round(luma),0,255))
        bg=self.background.apply(cleaned,learningRate=0. if unstable else 1/(15*self.hz))
        background=float(np.mean(bg[8:-8,8:-8]>0))
        of=0.
        if not (repeat or unstable):
            velocity=cv.calcOpticalFlowFarneback(self.prev_small,tiny,None,.5,2,11,2,5,1.1,0)
            if align>.23:
                velocity-=np.array([dx,dy],dtype=np.float32)
            mag=np.hypot(velocity[5:-5,5:-5,0],velocity[5:-5,5:-5,1])*self.hz
            of=float(np.mean(mag>=M["flow_pixels_per_half_second"]))
        self.prev=gray
        self.prev_small=tiny
        self.prev_bright=bright
        good=not repeat and not unstable and t>self.hz
        flags=[good and a>=b for a,b in ((amount,M["diff_fraction"]),(background,M["background_fraction"]),(of,M["flow_fraction"]))]
        return flags+[unstable,repeat], [amount,background,of,abs(luma),shift,bright_difference]


def run(a):
    cv.setNumThreads(2)
    a.out.mkdir(parents=True,exist_ok=True)
    quads=panel_quads(np.asarray(json.loads(a.monitor.read_bytes())["monitor_grid"]["grid_xy"]))
    dst=np.float32([[-.02*W,-.05*H],[1.02*W,-.05*H],[1.02*W,1.02*H],[-.02*W,1.02*H]])
    warp=[cv.getPerspectiveTransform(quads[i].astype(np.float32),dst) for i in INDICES]
    modes={hz:[Motion(hz) for _ in CAMS] for hz in (2,10)}
    out={hz:[] for hz in modes}
    audit={hz:Counter() for hz in modes}
    accum={hz:np.zeros((3,5),dtype=int) for hz in modes}
    signal={hz:np.zeros((3,6),dtype=float) for hz in modes}
    triggers=[]
    rss=[]
    t0=perf_counter()
    for n,frame in enumerate(capture(a.video)):
        panels=[cv.warpPerspective(frame,g,(W,H)) for g in warp]
        for hz,cams in modes.items():
            sub=10//hz
            if n%sub:
                continue
            for cam,(model,img) in enumerate(zip(cams,panels,strict=True)):
                data=model.step(img,n//sub)
                if data is not None:
                    flags,amounts=data
                    accum[hz][cam]+=flags
                    signal[hz][cam]+=amounts
                    if hz==10 and sum(flags[:3])>=2:
                        triggers.append([n,cam,int(sum(flags[:3]))])
            if n and not n%100:
                active=[[bool(x>=(hz*10*M["active_fraction_threshold_per_bin"])) for x in row[:3]] for row in accum[hz]]
                out[hz].append({"tick_2hz":n//5,"totals":accum[hz].tolist(),"active":active,
                    "signal_means":(signal[hz]/(hz*10)).tolist()})
                for i,names in enumerate(("A","B","C","nuisance","repeat")):
                    for j,c in enumerate(CAMS):
                        audit[hz][f"{c}|{names}"]+=int(accum[hz][j,i])
                accum[hz].fill(0)
                signal[hz].fill(0)
        if n and not n%3000:
            rss.append(psutil.Process().memory_info().rss/2**20)
            print(f"Native visual frames {n}/{LAST}",flush=True)
    if any(len(bins)!=123 for bins in out.values()):
        raise ValueError("Missing uniform field intervals")
    save(a.out/"bins.json",out)
    save(a.out/"triggers.json",triggers)
    save(a.out/"metrics.json",{"original":json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
        "-show_entries","stream=width,height,r_frame_rate,avg_frame_rate,duration","-of","json",str(a.video)]))["streams"][0],
        "native_decoded_monitor_ticks_10hz":LAST+1,"decimated_comparison_ticks_2hz":LAST//5+1,
        "elapsed_seconds_both_cadences":perf_counter()-t0,"sampled_peak_rss_mib":max(rss,default=None),
        "signal_tick_totals":audit,"sensor_channel_fps":None,
        "scope":"Brightness-adjusted within-view diff, adaptive foreground, and lightweight Farneback. Repeat/phase/light are proxy signals on the monitor clock. CPU vision and CUDA video decode. No image IDs or slot positions used."})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("video","monitor","out"):
        p.add_argument(k,type=Path)
    run(p.parse_args())
