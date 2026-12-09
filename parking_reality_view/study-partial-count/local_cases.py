"""Render highest disagreement cases for local visual review only."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from native import CAMS,read,save


def rectangle(image,box,color,thickness=2):
    l,t,r,b=map(round,box)
    cv.rectangle(image,(l,t),(r,b),color,thickness)


def run(native, automatic, work, out):
    data=json.loads(automatic.read_bytes())["rows"]
    manual=json.loads(work.read_bytes())["object_cases"]
    out.mkdir(exist_ok=True,parents=True)
    cases={}
    for cam in CAMS:
        by_camera=[(r["time_s"],r["cameras"][cam]) for r in data]
        drop=max(by_camera,key=lambda item:len(item[1]["partial_support"])-len(item[1]["mask_support"]))
        mask=max(by_camera,key=lambda item:len(item[1]["mask_support"]))
        choices=dict.fromkeys([drop[0],mask[0]])
        cards=[]
        for second,x in by_camera:
            if second not in choices:
                continue
            img=read(native/f"{cam}-{second*2:04d}.png")
            old=np.copy(img)
            new=np.copy(img)
            prior=x["counts"]["native_tiles"]
            for det in x["motion_boxes"][:prior]:
                rectangle(old,det["box"],(225,162,24))
            for det in x["partial_support"]:
                rectangle(new,det["box"],(10,131,253),3)
            for det in x["mask_support"]:
                rectangle(new,det["box"],(90,223,83),2)
            joined=np.hstack([old,new])
            band=np.full((28,joined.shape[1],3),23,np.uint8)
            label=f"{cam} {second}s | blue: B native tiles | orange: C partial | green: D mask support"
            cv.putText(band,label,(9,20),cv.FONT_HERSHEY_SIMPLEX,.6,(239,239,239),1,cv.LINE_AA)
            cards.append(np.vstack([band,joined]))
            cases.setdefault(cam,[]).append({"seconds":second,"counts":x["counts"]})
        save(out/f"case-{cam}.png",np.vstack(cards))
    kinds=Counter()
    for item in manual:
        kinds[item["state"]]+=1
        img=read(native/f'{item["camera"]}-{item["time_s"]*2:04d}.png')
        rectangle(img,item["box"],(30,218,240))
        n=f'work-{kinds[item["state"]]:02d}-{item["state"]}.png'
        save(out/n,img)
    (out/"case-index.json").write_text(json.dumps({"automatic":cases,"work_object_states":dict(kinds)},indent=2),
                                      encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("native","automatic","work","out"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
