"""Select diverse field review frames and export a blind local annotation page."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from detect82 import iou
from frames82 import VIEWS,image_write,save
from observe83 import stream


def select(rows):
    candidates=[r for r in rows if 1300<=r["frame"]<2458 and r["frame"]%5==0]
    used=[]
    for start,end in ((1300,1600),(1600,1930),(1930,2200),(2200,2458)):
        portion=[r for r in candidates if start<=r["frame"]<end]
        def crowd(r):
            return len(r["direct"])
        def nearby(r):
            q=r["direct"]
            return sum(.10<iou(x["box"],y["box"])<.65 for j,x in enumerate(q) for y in q[j+1:])
        def uncertain(r):
            small=sum(d["box"][3]-d["box"][1]<27 for d in r["direct"])
            return float(np.mean(np.asarray(r["glare"])>15))*4+small
        for name,criterion in (("밀집",crowd),("겹침",nearby),("작은 검출·밝기",uncertain)):
            allowed=[r for r in portion if all(abs(r["frame"]-z[0]["frame"])>=22 for z in used)]
            if allowed:
                used.append((max(allowed,key=criterion),name))
    return used


def outline(image,box):
    a,b,c,d=np.rint(box).astype(int)
    if c-a<16 or d-b<15:
        return None
    x=max(a-6,0);y=max(b-6,0);u=min(c+7,480);v=min(d+7,270)
    crop=image[y:v,x:u]
    w=c-a;h=d-b
    rect=(max(1,a-x),max(1,b-y),min(w,u-x-2),min(h,v-y-2))
    if min(rect[2:])<8 or rect[0]+rect[2]>=crop.shape[1] or rect[1]+rect[3]>=crop.shape[0]:
        return None
    mask=np.zeros(crop.shape[:2],np.uint8)
    try:
        cv.grabCut(crop,mask,rect,np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),2,cv.GC_INIT_WITH_RECT)
    except cv.error:
        return None
    contours,_=cv.findContours((mask%2).astype(np.uint8),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    contour=max(contours,key=cv.contourArea,default=None)
    if contour is None or cv.contourArea(contour)<.19*w*h:
        return None
    approx=cv.approxPolyDP(contour,1.7,True)[:,0]+[x,y]
    return approx.tolist()


def main(a):
    a.out.mkdir(parents=True,exist_ok=True)
    queue=[]
    outline_counts={}
    for tile in VIEWS:
        rows=list(stream(a.observations/f"{tile}.jsonl"))
        cap=cv.VideoCapture(str(a.r82/"viewer-final"/tile/"cctv.mp4"))
        contour_count=0
        try:
            for row,why in select(rows):
                tick=row["frame"]
                ident=f"{tile}-{tick}"
                cap.set(cv.CAP_PROP_POS_FRAMES,tick)
                ok,image=cap.read()
                if not ok:
                    raise OSError(f"Cannot read {ident}")
                filename=f"{ident}.png"
                image_write(a.out/filename,image)
                proposed=[]
                for d in row["direct"]:
                    contour=outline(image,d["box"])
                    contour_count+=contour is not None
                    proposed.append({**d,"outline_candidate":contour})
                queue.append({"key":ident,"camera":tile,"time":tick/2,"sampling_evidence":why,"image":filename,
                              "predictions":proposed,"label_state":"UNLABELED"})
        finally:
            cap.release()
        outline_counts[tile]=contour_count
    save(a.out/"queue.json",{"frames":len(queue),"unlabeled":len(queue),"contour_proposals":outline_counts,
                            "evidence":"GrabCut contour proposals on selected review frames; bounding boxes are the full-run outline proxy."})
    text=Path(__file__).with_name("review83.html").read_text(encoding="utf-8")
    (a.out/"index.html").write_text(text.replace("__PAYLOAD__",json.dumps(queue,separators=(",",":"),ensure_ascii=False)),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("observations","r82","out"):
        p.add_argument(k,type=Path)
    main(p.parse_args())
