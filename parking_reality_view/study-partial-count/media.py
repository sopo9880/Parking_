"""Generate aggregate public figures and a local evidence video."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2 as cv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from native import CAMS,read,save


def panel(ax,metrics):
    x=np.arange(3)
    tests=[("archive_direct","Archived A","#83979f"),("native_full","Native full","#137a70"),
           ("native_tiles","B · tiles","#c2783c"),("work_selective_past","Work · selective past","#2f4d7e")]
    for idx,(key,label,color) in enumerate(tests):
        points=[metrics["panel_metrics"][cam][key]["absolute"]["mae"] for cam in CAMS]
        bars=ax.bar(x+(idx-1.5)*.19,points,.175,label=label,color=color)
        ax.bar_label(bars,fmt="%.2f",padding=4,fontsize=9)
    ax.set(xticks=x,xticklabels=["Upper left","Lower left","Lower right"],ylabel="MAE (vehicles)",
           ylim=(0,2.32),title="Per-camera counts")
    ax.legend(loc="upper right",ncols=2,frameon=False)


def total(ax,metrics):
    labels=[("fixed_18","Fixed 18"),("previous_work_offline","Previous Work · offline"),
            ("work_current_frame_sum","Work · current plates"),("work_selective_past_sum","Work · selective past"),
            ("work_current_evidence_dedup","Work · recent overlap"),("native_full_sum","Native full"),
            ("partial_sum","C · partial"),("partial_mask_sum","D · mask"),
            ("past_partial_sum","E · past support"),("motion_separated_sum","F · motion split")]
    data=metrics["seeded_history_metrics"]
    vals=[data[key]["mae"] for key,_ in labels]
    bars=ax.barh([label for _,label in labels],vals,
                 color=["#87999b","#137a70","#2f4d7e","#2f4d7e","#2f4d7e"]+["#bd7643"]*5,height=.65)
    ax.invert_yaxis()
    ax.bar_label(bars,fmt="%.3f",padding=4,fontsize=9)
    ax.set(xlim=(0,5.15),xlabel="MAE (vehicles)",title="Relative count · 123 timestamps after initialization")


def provenance(ax,metrics):
    old=metrics["old_work_audit"]
    keys=("silver_suv","dark_reversing_sedan","silver_sedan")
    names=("Silver SUV","Dark reversing sedan","Silver sedan")
    x=np.arange(3)
    first=ax.bar(x-.16,[old["previous_pairs_counted_by_hypothesis"][a] for a in keys],.30,color="#8da2a5",
                 label="Previously credited")
    second=ax.bar(x+.16,[old["also_seen_in_new_current_or_prior_only_review"][a] for a in keys],.30,
                  color="#137a70",label="New short-window visual candidate")
    ax.bar_label(first,padding=4)
    ax.bar_label(second,padding=4)
    ax.set(xticks=x,xticklabels=names,ylabel="Candidate occurrences",ylim=(0,134),
           title="Cross-view overlap records")
    ax.legend(loc="upper right",frameon=False)


def mp4(directory,prefix,dest,n):
    subprocess.run(["ffmpeg","-y","-v","error","-framerate","1/4","-i",str(directory/f"{prefix}-%d.png"),
                    "-frames:v",str(96*n),"-vf","fps=24","-c:v","libx264","-pix_fmt","yuv420p",
                    "-movflags","+faststart",str(dest)],check=True)


def render(metrics,local,public):
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"#f6faf8",
                         "axes.facecolor":"#f6faf8","font.size":11,"axes.titleweight":"bold"})
    plots=[panel,total,provenance]
    fig,axes=plt.subplots(3,1,figsize=(11,13),layout="constrained",gridspec_kw={"height_ratios":[1,1.35,1]})
    for plot,axis in zip(plots,axes,strict=True):
        plot(axis,metrics)
    fig.savefig(public/"comparison.png",dpi=152)
    plt.close(fig)
    for i,plot in enumerate(plots):
        fig,ax=plt.subplots(figsize=(12.8,7.2),layout="constrained")
        fig.suptitle("Parking Reality View · Partial vehicle evidence",fontsize=22,fontweight="bold")
        plot(ax,metrics)
        fig.savefig(local/f"public-{i}.png",dpi=100)
        plt.close(fig)
    mp4(local,"public",public/"results-demo.mp4",3)

    for i,cam in enumerate(CAMS):
        panel_image=read(local/"cases"/f"case-{cam}.png")
        h,w=panel_image.shape[:2]
        ratio=min(1280/w,720/h)
        thumb=cv.resize(panel_image,(int(w*ratio),int(h*ratio)),interpolation=cv.INTER_AREA)
        background=np.full((720,1280,3),22,np.uint8)
        y,x=(720-thumb.shape[0])//2,(1280-thumb.shape[1])//2
        background[y:y+thumb.shape[0],x:x+thumb.shape[1]]=thumb
        save(local/f"local-slide-{i}.png",background)
    mp4(local,"local-slide",local/"detector-execution-local.mp4",3)


def resolution_comparison(local):
    picks=[("top_left",0,(0,18,114,185)),("bottom_left",0,(350,38,665,140)),
           ("bottom_right",0,(530,64,860,230))]
    cards=[]
    for cam,t,coords in picks:
        image=read(local/"native"/f"{cam}-{t*2:04d}.png")
        low=cv.resize(cv.resize(image,(480,270),interpolation=cv.INTER_AREA),(864,486),interpolation=cv.INTER_CUBIC)
        l,y,r,b=coords
        row=[]
        for label,frame in [("Native pixels",image),("480x270 area + bicubic",low)]:
            crop=cv.resize(frame[y:b,l:r],(395,160))
            card=cv.copyMakeBorder(crop,28,0,0,0,cv.BORDER_CONSTANT,value=20)
            cv.putText(card,f"{cam} | {label}",(6,20),cv.FONT_HERSHEY_SIMPLEX,.50,(255,255,255),1,cv.LINE_AA)
            row.append(card)
        cards.append(np.hstack(row))
    save(local/"resolution-comparison-local.png",np.vstack(cards))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("local",type=Path)
    p.add_argument("public",type=Path)
    a=p.parse_args()
    render(json.loads((a.public/"metrics.json").read_bytes()),a.local,a.public)
    resolution_comparison(a.local)
