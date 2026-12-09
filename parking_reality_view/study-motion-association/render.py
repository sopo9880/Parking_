"""Generate public aggregate figures and synthetic replay, plus private CCTV replay."""
import argparse
import json
from pathlib import Path
import sys

import cv2 as cv
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from prepare import field_cases, read
from synthetic import generate

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"study-moving-count"))
from media import h264

TITLE="#17304a"
DISPLAY={"legacy":"Geometry","stationary_veto":"Stationary veto","prediction":"Prediction",
         "prediction_flow":"Pred. + flow","prediction_appearance":"Pred. + appearance",
         "combined":"Combined","bytetrack":"ByteTrack","botsort":"BoT-SORT",
         "botsort_appearance":"BoT-SORT + appearance","archived_original":"71a472b archive"}


def plot(metrics,out):
    fig,axes=plt.subplots(2,2,figsize=(13,8),dpi=135)
    fig.patch.set_facecolor("#f2f5f8")
    fig.subplots_adjust(left=.18,right=.97,bottom=.10,top=.83,wspace=.47,hspace=.33)
    fig.text(.075,.933,"Moving-vehicle ID association",fontsize=24,weight="bold",color=TITLE)
    fig.text(.075,.886,"Known seed identity  /  Correct visible links and wrong assignments",fontsize=11,color=TITLE)
    titles={"field":"CCTV regressions","synthetic":"Synthetic stress tests",
            "KITTI_native":"KITTI cached frames","KITTI_degraded":"KITTI with downscale and JPEG"}
    handles=None
    for (group,title),ax in zip(titles.items(),axes.flat,strict=True):
        scores=metrics["groups"][group]
        selected=[k for k in DISPLAY if k in scores and k!="archived_original"]
        y=np.arange(len(selected))
        a=ax.barh(y-.17,[scores[k]["correct"] for k in selected],height=.28,color="#21887d",label="Correct links")
        b=ax.barh(y+.17,[scores[k]["wrong"] for k in selected],height=.28,color="#cb7453",label="Wrong assignments")
        ax.set(yticks=y,yticklabels=[DISPLAY[k] for k in selected],title=title)
        ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.grid(axis="x",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(axis="y",labelsize=8)
        handles=(a,b)
    fig.legend(handles,["Correct links","Wrong assignments"],loc="lower left",bbox_to_anchor=(.075,.02),
               frameon=False,ncol=2)
    fig.savefig(out/"association-comparison.png")
    plt.close(fig)


def tile(canvas,t,boxes,gray,pick,truth,method,x,y):
    image=cv.resize(cv.cvtColor(gray,cv.COLOR_GRAY2BGR),(565,318),interpolation=cv.INTER_LINEAR)
    def draw(box,color,weight):
        a,b,c,d=np.rint(box[:4]*[565/864,318/486,565/864,318/486]).astype(int)
        cv.rectangle(image,(a,b),(c,d),color,weight,cv.LINE_AA)
    if isinstance(truth,int):
        draw(boxes[truth],(239,203,91),1)
    if pick is not None:
        draw(boxes[pick],(155,226,77) if pick==truth else (175,178,181) if truth=="?" else (87,90,251),2)
    status="Held" if pick is None else "Correct link" if pick==truth else "Wrong link" if truth!="?" else "Unscored"
    cv.putText(image,f"{method}   |   {status}",(10,27),0,.64,(252,252,252),2,cv.LINE_AA)
    canvas[y:y+318,x:x+565]=image


def replay(clip,details,choices):
    for i,(t,boxes,gray) in enumerate(clip.frames):
        page=np.zeros((678,1200,3),np.uint8)
        page[:]=(43,30,20)
        cv.putText(page,f"{clip.name.replace('_',' ')}  |  {t:.1f}s",(25,46),0,.93,(255,255,255),2,cv.LINE_AA)
        known=details[choices[0]]["known"].get(str(i),"?")
        for x,kind in zip((22,613),choices,strict=True):
            tile(page,t,boxes,gray,details[kind]["links"][i],known,DISPLAY[kind],x,112)
        cv.putText(page,"Blue outline: labeled target    Green: retained ID    Red: wrong assignment",
                   (25,493),0,.66,(227,241,251),1,cv.LINE_AA)
        yield page


def video(archive,out,public):
    rows=read(out/"details-local.json")
    mapping={}
    for row in rows:
        mapping.setdefault(row["clip"],{})[row["algorithm"]]=row
    def synthetic():
        for name in ("occlusion_return","parallel_pass","park_near_neighbor"):
            clip,_,_,_=generate(name,5,2021)
            for frame in replay(clip,mapping[clip.name],("legacy","stationary_veto")):
                yield frame
    h264(public/"synthetic-association-demo.mp4",5,synthetic())

    def field():
        for name,(clip,_) in field_cases(archive).items():
            for frame in replay(clip,mapping[name],("legacy","stationary_veto")):
                yield frame
                if clip.fps==2:
                    yield frame
    h264(out/"field-regressions-local.mp4",5,field())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","out","public"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    plot(read(a.public/"metrics.json"),a.public)
    video(a.archive,a.out,a.public)
