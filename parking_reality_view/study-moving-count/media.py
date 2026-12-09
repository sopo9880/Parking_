"""Render reports from evaluated aggregates and keep CCTV playback local."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2 as cv
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from survey import CAMS

NAVY="#132438"
TEAL="#177c75"
ORANGE="#d37144"
VIEW_W,VIEW_H=1200,678


def h264(target,fps,frames,size= (VIEW_W,VIEW_H)):
    width,height=size
    command=["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","bgr24",
             "-s",f"{width}x{height}","-r",str(fps),"-i","-","-an","-c:v","libx264",
             "-preset","fast","-pix_fmt","yuv420p","-movflags","+faststart",str(target)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as ff:
        try:
            for frame in frames:
                ff.stdin.write(np.ascontiguousarray(frame).tobytes())
        finally:
            ff.stdin.close()
        if ff.wait():
            raise RuntimeError(f"FFmpeg failed for {target}")


def dashboard(series,metrics):
    fig=plt.figure(figsize=(12,6.78),dpi=100,facecolor="#f1f4f7")
    fig.text(.075,.93,"Moving-vehicle tracking",color=NAVY,fontsize=25,weight="bold")
    fig.text(.075,.88,"Development CCTV recording  /  20 min 30 sec  /  external boundary unverified",
             color="#436073",fontsize=11)
    grid=fig.add_gridspec(2,2,left=.083,right=.955,top=.81,bottom=.135,hspace=.58,wspace=.37,
                          height_ratios=[1.45,1])
    level=fig.add_subplot(grid[0,:])
    overlap=fig.add_subplot(grid[1,0])
    delay=fig.add_subplot(grid[1,1])
    for ax in (level,overlap,delay):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.17)
        ax.set_axisbelow(True)
    x=np.asarray(series["times"])/60
    level.step(x,series["history"],where="post",color=TEAL,linewidth=2,label="Historical count")
    level.plot(x,series["methods"]["A_fixed_18"],color=ORANGE,linewidth=1.8,ls="--",
               label="Seed, visual, and automatic counters")
    level.set(xlim=(0,20.5),ylim=(17.65,20.45),ylabel="Vehicles",xlabel="Recording time (min)")
    level.yaxis.set_major_locator(MaxNLocator(integer=True))
    level.legend(loc="upper right",fontsize=9)
    progress=level.axvline(0,color=NAVY,alpha=.18,lw=1)
    progress.set_visible(False)
    t=metrics["temporal_comparison"]
    f=metrics["flow_guard_trial"]
    labels=["Any candidate","One track covers >= 50%","Light-change IDs"]
    xbar=np.arange(len(labels))
    for shift,color,label,values in [
        (-.16,NAVY,"Motion gate",[t["at_least_one_timed_motion_track"],t["single_track_coverage_at_least_half"],f["flash_window_starts_before"]]),
        (.16,TEAL,"Flow guard",[f["matched_windows"],f["single_track_half_coverage"],f["flash_window_starts_after"]])]:
        bars=overlap.bar(xbar+shift,values,.29,color=color,label=label)
        overlap.bar_label(bars,fontsize=8,padding=2)
    overlap.set(xticks=xbar,xticklabels=labels,ylim=(0,44),title="Temporal overlap with Work observations")
    overlap.tick_params(axis="x",labelsize=8)
    overlap.legend(loc="upper right",fontsize=8)
    bars=delay.bar(["Motion gate","Flow guard"],[metrics["automatic_execution"]["seconds"],f["runtime"]["seconds"]],
                   color=[NAVY,TEAL],width=.52)
    delay.bar_label(bars,fmt="%.1f s",fontsize=9,padding=4)
    delay.set(title="Whole-recording replay time",ylim=(0,72),ylabel="Seconds")
    baseline=metrics["counter_scores"]["A_fixed_18"]
    footer=fig.text(.075,.045,
        f'MAE {baseline["mae"]:.3f}   /   Exact {baseline["exact_n"]}/{baseline["level_n"]}   /   Historical changes matched 0/14   /   Confirmed external crossings 0',
        color=NAVY,fontsize=11,weight="bold")
    return fig,progress,footer


def local_playback(root,automatic):
    windows=[(28,49),(230,247),(939,957),(1017,1035)]
    readers={cam:cv.VideoCapture(str(root/"panels"/f"{cam}.mp4")) for cam in CAMS}
    points={}
    for cam in CAMS:
        cache={}
        for tr in automatic["tracks"][cam]:
            for p in tr["path"]:
                cache.setdefault(round(p["time_s"]*2),[]).append((tr,p))
        points[cam]=cache

    try:
        for start,end in windows:
            for reader in readers.values():
                reader.set(cv.CAP_PROP_POS_FRAMES,start*2)
            for tick in range(start*2,end*2+1):
                canvas=np.full((VIEW_H,VIEW_W,3),(31,25,18),np.uint8)
                cv.putText(canvas,"Moving-only tracking | local CCTV playback",(24,42),0,.9,(255,255,255),2,cv.LINE_AA)
                cv.putText(canvas,f"t={tick/2:07.1f}s   External crossings verified: 0   Counter: 18",
                           (24,75),0,.64,(224,232,242),1,cv.LINE_AA)
                for cam,(x,y) in zip(CAMS,[(21,104),(608,104),(21,393)]):
                    ok,frame=readers[cam].read()
                    if not ok:
                        raise OSError(f"Could not replay {cam} at {tick}")
                    for track,item in points[cam].get(tick,[]):
                        l,t,r,b=[round(z) for z in item["box"]]
                        tone=(55,240,125) if item["state"] in {"MOVING","MOTION_ONSET"} else (80,210,247)
                        cv.rectangle(frame,(l,t),(r,b),tone,2)
                        cv.putText(frame,f'{track["id"]} {item["state"]}',(l,max(15,t-4)),0,.48,tone,1,cv.LINE_AA)
                    canvas[y:y+271,x:x+480]=cv.resize(frame,(480,271),interpolation=cv.INTER_AREA)
                    cv.putText(canvas,cam.replace("_"," ").upper(),(x+6,y+23),0,.59,(255,255,255),2,cv.LINE_AA)
                cv.putText(canvas,"Only moving episodes receive track IDs.",(606,450),0,.61,(222,233,241),1,cv.LINE_AA)
                cv.putText(canvas,"Screen exit stays a candidate.",(606,482),0,.61,(222,233,241),1,cv.LINE_AA)
                cv.putText(canvas,"Local research media",(606,625),0,.5,(182,192,210),1,cv.LINE_AA)
                yield canvas
    finally:
        for reader in readers.values():
            reader.release()


def read(path):
    return json.loads(path.read_bytes())


def main(root,public):
    fig,progress,footer=dashboard(read(root/"scoring-local.json"),read(public/"metrics.json"))
    fig.savefig(public/"vehicle-count-comparison.png",dpi=145)
    progress.set_visible(True)

    def frames():
        for minute in np.linspace(0,20.5,144):
            progress.set_xdata([minute,minute])
            footer.set_text(f"Replay time {int(minute):02d}:{int(minute%1*60):02d}   /   Counter 18   /   Confirmed external crossings 0")
            fig.canvas.draw()
            painted=np.asarray(fig.canvas.buffer_rgba())
            yield cv.cvtColor(painted,cv.COLOR_RGBA2BGR)

    h264(public/"results-demo.mp4",12,frames())
    plt.close(fig)
    local=local_playback(root,read(root/"automatic-stage.json"))

    def local_frames():
        for i,frame in enumerate(local):
            if i==48:
                cv.imwrite(str(root/"viewer-run-local.png"),frame)
            yield frame

    h264(root/"moving-tracker-local.mp4",2,local_frames())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("public",type=Path)
    main(**vars(p.parse_args()))
