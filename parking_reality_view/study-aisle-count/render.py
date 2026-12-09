"""Publish aggregate plots and retain the synchronized annotated CCTV replay locally."""
import argparse
import json
from pathlib import Path
import sys

import cv2 as cv
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "study-moving-count"))
from media import h264

CAMS = ("top_left","bottom_left","bottom_right")
REGIONS = ("Unknown","Aisle","Parking","Off-view direction")
COLORS = ("#334156","#309eab","#ba9464","#d95d58")
TITLE = "#142b43"


def read(path):
    return json.loads(path.read_bytes())


def region_plot(masks, metrics, public):
    fig, axes = plt.subplots(1,3,figsize=(12,3.4),dpi=115)
    fig.subplots_adjust(left=.035,right=.98,top=.68,bottom=.24,wspace=.08)
    fig.text(.04,.86,"Automatically learned camera regions",size=21,weight="bold",color=TITLE)
    fig.text(.04,.77,"Functional image coordinates   /   360 seconds of calibration",size=10,color="#445e76")
    for cam,ax in zip(CAMS,axes,strict=True):
        ax.imshow(masks[cam],cmap=ListedColormap(COLORS),vmin=0,vmax=3,interpolation="nearest")
        unknown=metrics["zones"][cam]["region_pct"]["U"]
        ax.set_title(cam.replace("_"," ").title() + f"  |  Unknown {unknown:.1f}%",size=10)
        ax.axis("off")
    patches=[Patch(color=color,label=region) for color,region in zip(COLORS,REGIONS,strict=True)]
    fig.legend(handles=patches,loc="lower center",bbox_to_anchor=(.5,.05),ncol=4,frameon=False)
    fig.savefig(public/"automatic-regions.png")
    plt.close(fig)


def score_plot(series, public):
    fig, axes = plt.subplots(2,1,sharex=True,figsize=(12,6.78),dpi=100)
    fig.patch.set_facecolor("#f3f6f9")
    fig.subplots_adjust(left=.08,right=.95,bottom=.19,top=.80,hspace=.3)
    fig.text(.08,.93,"Aisle-based parking count",size=24,weight="bold",color=TITLE)
    fig.text(.08,.88,"Historical comparison  /  Recorded decision time  /  10-second samples",color="#445e76")
    x=np.array(series["times"])/60
    cursor=[]
    for name,ax in zip(("unique","occupied"),axes,strict=True):
        y=series["references"][name]
        ax.step(x,y,where="post",color=TITLE,lw=2.7,label="Historical count")
        for key, color, style, label in [
            ("A","#8793a0",":","A/B fixed and verified boundary"),("C","#976341","--","C Prior circumstantial"),
            ("D","#0e8a82","-","D Work aisle"),("E_2fps_causal","#872c77","--","E Automatic 2 Hz"),
            ("E_5fps_causal","#3566bc","-.","E Automatic 5 Hz")]:
            ax.step(x,series["predictions"][key],where="post",color=color,ls=style,lw=1.55,label=label)
        ax.set(ylabel="Unique count" if name=="unique" else "Occupied spaces",xlim=(0,20.5))
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.grid(axis="y",alpha=.18)
        ax.spines[["right","top"]].set_visible(False)
        cursor.append(ax.axvline(0,alpha=.3,color=TITLE,visible=False))
    axes[1].set_xlabel("Recording time (minutes)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,bbox_to_anchor=(.075,.068),loc="lower left",fontsize=8,frameon=False)
    fig.text(.08,.027,"E indicates an off-view route direction. Facility exits remain unverified.",fontsize=9,color=TITLE)
    fig.savefig(public/"count-comparison.png",dpi=135)
    for line in cursor:
        line.set_visible(True)

    def rec():
        for t in np.linspace(0,20.5,120):
            for line in cursor:
                line.set_xdata([t,t])
            fig.canvas.draw()
            yield cv.cvtColor(np.asarray(fig.canvas.buffer_rgba()),cv.COLOR_RGBA2BGR)

    h264(public/"results-demo.mp4",12,rec())
    plt.close(fig)


def local_replay(panels, masks, local, full, causal):
    captures = {cam:cv.VideoCapture(str(panels/f"{cam}.mp4")) for cam in CAMS}
    palette=np.array([[int(c[5:7],16),int(c[3:5],16),int(c[1:3],16)] for c in COLORS],np.uint8)
    points={}
    for tag,source in (("full",full),("causal",causal)):
        points[tag]={cam:{} for cam in CAMS}
        for cam,tracks in source["tracks"].items():
            for track in tracks:
                for index,(t,box) in enumerate(track["path"]):
                    tail = [((b[0]+b[2])/2,b[3]) for when,b in track["path"][max(0,index-10):index+1]
                            if t-when <= 5]
                    points[tag][cam].setdefault(round(2*t),[]).append((track["id"],box,tail))

    def video():
        for start,end in ((184,201),(232,257),(939,960),(1007,1031)):
            tag="full" if end < 360 else "causal"
            for cap in captures.values():
                cap.set(cv.CAP_PROP_POS_FRAMES,start*2)
            for frame_no in range(start*2,end*2+1):
                bg=np.full((678,1200,3),(37,28,21),np.uint8)
                cv.putText(bg,f"Aisle evidence   |   {frame_no/2:.1f}s   |   2 Hz {tag} map",(25,50),0,1,(255,255,255),2,cv.LINE_AA)
                for cam,(x,y) in zip(CAMS,[(20,77),(606,77),(20,371)],strict=True):
                    ok,img=captures[cam].read()
                    if not ok:
                        raise OSError(f"Unable to replay {cam} {frame_no}")
                    labels = cv.resize(masks[cam],(864,486),interpolation=cv.INTER_NEAREST)
                    tint=palette[labels]
                    composed=cv.addWeighted(img,.74,tint,.26,0)
                    for episode,box,tail in points[tag][cam].get(frame_no,[]):
                        if len(tail)>1:
                            cv.polylines(composed,[np.rint(tail).astype(np.int32)],False,(255,236,150),2,cv.LINE_AA)
                        l,t,r,b=map(int,box[:4])
                        cv.rectangle(composed,(l,t),(r,b),(255,246,205),3)
                        cv.putText(composed,str(episode),(l,max(t-5,15)),0,.75,(225,240,255),2,cv.LINE_AA)
                    bg[y:y+268,x:x+477] = cv.resize(composed,(477,268))
                    cv.putText(bg,cam.replace("_"," ").title(),(x+7,y+21),0,.65,(255,255,255),2,cv.LINE_AA)
                for i,(color,label) in enumerate(zip(palette,REGIONS,strict=True)):
                    y=420+i*42
                    cv.rectangle(bg,(613,y-17),(633,y+3),tuple(map(int,color)),-1)
                    cv.putText(bg,label,(649,y),0,.65,(247,247,247),1,cv.LINE_AA)
                cv.putText(bg,"Estimated directions; no verified facility boundary.",(606,622),0,.57,(225,225,225),1,cv.LINE_AA)
                if frame_no == 2*947:
                    cv.imwrite(str(local/"actual-execution.png"),bg)
                yield bg
    try:
        h264(local/"actual-cctv-aisle.mp4",2,video())
    finally:
        for cap in captures.values():
            cap.release()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("local","panels","public"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    masks={cam:np.load(a.local/f"zones-{cam}.npy") for cam in CAMS}
    metrics=read(a.public/"metrics.json")
    region_plot(masks,metrics,a.public)
    score_plot(read(a.local/"scoring-local.json"),a.public)
    local_replay(a.panels,masks,a.local,read(a.local/"2fps_fixed_map_retrospective.json"),
                 read(a.local/"2fps_causal.json"))
