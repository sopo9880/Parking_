"""Local image-only survey: grids and traffic evidence without detector or truth."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

CAMS=("top_left","bottom_left","bottom_right")


def write(path,array):
    ok,data=cv.imencode(".png",array)
    if not ok:
        raise ValueError(path)
    path.write_bytes(data.tobytes())


def tile(image,text,width=160,height=90):
    canvas=cv.copyMakeBorder(cv.resize(image,(width,height)),0,19,0,0,cv.BORDER_CONSTANT,value=20)
    cv.putText(canvas,text,(3,height+14),cv.FONT_HERSHEY_SIMPLEX,.39,245,1,cv.LINE_AA)
    return canvas


def grid(cards,columns):
    empty=np.zeros_like(cards[0])
    cards=cards+[empty]*((-len(cards))%columns)
    return np.vstack([np.hstack(cards[i:i+columns]) for i in range(0,len(cards),columns)])


def survey(a):
    a.out.mkdir(parents=True,exist_ok=True)
    metrics={}
    for cam in CAMS:
        vp=cv.VideoCapture(str(a.r83/"reality-view"/cam/"cctv.mp4"))
        cards=[]
        peak=[]
        heat=np.zeros((135,240),float)
        prev=None
        blank=[]
        for t in range(2461):
            ok,img=vp.read()
            if not ok:
                raise OSError(f"Missing {cam} frame {t}")
            g=cv.cvtColor(cv.resize(img,(240,135),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
            if t%40==0:
                cards.append(tile(g,f"{t//2:04d}s"))
            if t%200==0:
                blank.append(g)
            if prev is not None:
                d=g.astype(np.int16)-prev.astype(np.int16)
                d=np.abs(d-np.median(d))
                mask=np.uint8(d>23)
                mask=cv.morphologyEx(mask,cv.MORPH_OPEN,np.ones((3,3),np.uint8))
                _,lab,stat,_=cv.connectedComponentsWithStats(mask)
                parts=[j for j,a0 in enumerate(stat[:,cv.CC_STAT_AREA]) if j and 42<=a0<=5000]
                scored=sum(stat[j,cv.CC_STAT_AREA] for j in parts)
                if parts:
                    heat+=np.isin(lab,parts)
                peak.append([t/2,int(scored)])
            prev=g
        vp.release()
        write(a.out/f"overview-{cam}.png",grid(cards,8))
        base=np.uint8(np.median(blank,axis=0))
        # Export a local reference only; no claim that unobserved places are occupied or empty.
        view=cv.normalize(np.sqrt(heat),None,0,255,cv.NORM_MINMAX,dtype=cv.CV_8U)
        write(a.out/f"activity-{cam}.png",np.hstack([base,view]))
        np.save(a.out/f"activity-{cam}.npy",heat)
        chosen=[]
        for sec,signal in sorted(peak,key=lambda r:r[1],reverse=True):
            if all(abs(sec-x[0])>=6 for x in chosen):
                chosen.append([sec,signal])
            if len(chosen)==28:
                break
        metrics[cam]={"frames":2461,"image_change_peaks":sorted(chosen),"frames_with_component_change":sum(v>0 for _,v in peak),
                      "peak_activity_pixels_240x135":int(heat.max())}
    (a.out/"pixels.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("r83",type=Path)
    p.add_argument("out",type=Path)
    survey(p.parse_args())
