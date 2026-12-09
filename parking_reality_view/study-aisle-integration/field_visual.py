"""Private CCTV comparison from exact archived 2/5 Hz pixel samples."""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from run_compare import CAMS, read
from prepare import FIELD


def point(box):
    x1,y1,x2,y2=box[:4]
    return round((x1+x2)*565/1728),round(y2*318/486)


def mark(image,trace,t,color):
    observations=[(when,row) for when,row in trace["path"] if t-2.5 <= when <= t+1e-6]
    if not observations:
        return
    points=np.array([point(box) for _,box in observations],np.int32)
    if len(points) > 1:
        cv.polylines(image,[points],False,color,2,cv.LINE_AA)
    when,box=observations[-1]
    if abs(when-t) <= .005:
        l,top,r,b=np.rint(np.array(box[:4])*[565/864,318/486,565/864,318/486]).astype(int)
        cv.rectangle(image,(l,top),(r,b),color,2,cv.LINE_AA)
        cv.putText(image,str(trace["id"]),(l,max(16,top-6)),0,.57,color,2,cv.LINE_AA)


def source(archive):
    gray=np.load(archive / "gray.npy",mmap_mode="r")
    import json
    with (archive / "detections.jsonl").open(encoding="utf-8") as f:
        keys={json.loads(line)[0]:i for i,line in enumerate(f)}
    return gray,keys


def clip(archive,out):
    from media import h264
    scoring=read(out/"scoring-local.json")
    gray,keys=source(archive)
    once={
        tag:read(out/f"{tag}.json") for tag in scoring["events"]
    }
    samples=[]
    for name,rate,cam,_,end in FIELD:
        part=scoring["failures"][name]
        first=min(track["first_s"] for track in part[f"{rate}fps_causal_base"]["paths_local"])
        samples.append((name,rate,cam,first-1,end,"causal"))
    samples += [("early approach split",5,"bottom_left",185,194,"fixed_map_retrospective"),
                ("early parking maneuver",5,"bottom_left",241,261,"fixed_map_retrospective"),
                ("later parking maneuver",5,"bottom_left",987,1004,"causal")]

    def frames():
        stills=[]
        for name,rate,camera,start,end,mode in samples:
            cam=CAMS.index(camera)
            alpha=[f"{rate}fps_{mode}_{arm}" for arm in ("base","guard")]
            times=[t for t in sorted(keys) if t%(10//rate)==0 and start*10<=t<=end*10]
            for tenth in times:
                t=tenth/10
                canvas=np.full((678,1200,3),(45,29,19),np.uint8)
                cv.putText(canvas,f"{name.replace('_',' ').title()}  |  {camera.replace('_',' ')}  |  {t:.1f}s",
                           (24,52),0,.86,(247,247,247),2,cv.LINE_AA)
                if name in scoring["failures"]:
                    evidence=scoring["failures"][name]
                else:
                    evidence=None
                for tag, x, label in zip(alpha,(21,614),("BASE","STATIONARY VETO"),strict=True):
                    panel=cv.cvtColor(cv.resize(gray[keys[tenth],cam],(565,318)),cv.COLOR_GRAY2BGR)
                    pool=once[tag]["tracks"][camera]
                    if evidence:
                        episode_ids={z["track"] for z in evidence[tag]["paths_local"]}
                        pool=[tr for tr in pool if tr["id"] in episode_ids]
                    if name in {"early approach split","early parking maneuver"}:
                        identity = {27} if label=="BASE" else {36,37}
                        pool=[tr for tr in pool if tr["id"] in identity]
                    for track in pool:
                        mark(panel,track,t,(100,238,251))
                    for row in once[tag]["rejected"].get(camera,[]):
                        if abs(row["time_s"]-t) > .005:
                            continue
                        p,q=row["box"][:2],row["box"][2:4]
                        cv.rectangle(panel,(round(p[0]*565/864),round(p[1]*318/486)),
                                     (round(q[0]*565/864),round(q[1]*318/486)),(113,105,250),1,cv.LINE_AA)
                    canvas[100:418,x:x+565]=panel
                    cv.putText(canvas,label,(x,456),0,.68,(249,248,243),2,cv.LINE_AA)
                    count=18+sum(e["delta"] for e in once[tag]["events"] if e["decision_s"]<=t)
                    cv.putText(canvas,f"Estimated count  {count}",(x,490),0,.66,(201,226,242),1,cv.LINE_AA)
                cv.putText(canvas,"Causal start at 360s" if mode=="causal" else "Fixed-map retrospective at the start",
                           (25,559),0,.67,(199,220,234),1,cv.LINE_AA)
                cv.putText(canvas,"Yellow: moving ID path   /   Red: proposed link held back",
                           (25,586),0,.61,(226,234,244),1,cv.LINE_AA)
                if any(abs(t-mark)<.04 for mark in (788.5,814.5,911.0)):
                    stills.append(cv.resize(canvas,(780,440)))
                for _ in range(10//rate):
                    yield canvas
        if stills:
            cv.imwrite(str(out/"failure-comparison-local.png"),np.vstack(stills))

    h264(out/"actual-cctv-comparison.mp4",10,frames())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    clip(a.archive,a.out)
