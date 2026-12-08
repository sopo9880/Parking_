"""Produce local sample-synchronized playback and generate viewer data."""
import argparse
from collections import defaultdict, deque
from pathlib import Path
import subprocess

import cv2 as cv
import numpy as np

from assess import load, save
from geometry79 import ground
from calibrate import read_at
from track import FPS, VIEWS


def encode(src, dest):
    subprocess.run(["ffmpeg","-nostdin","-v","error","-n","-i",str(src),"-an","-c:v","libx264",
                    "-preset","fast","-crf","21","-pix_fmt","yuv420p","-movflags","+faststart",
                    str(dest)],check=True)


def choose_scene(motion):
    candidates = [s for report in motion for s in report["straight_segments"]]
    if not candidates:
        return 30.
    best = max(candidates,key=lambda s: np.linalg.norm(np.diff(s["line"],axis=0)))
    return max(0,np.floor(best["start"]-4))


def data_for_playback(rows, scene, count):
    by_frame = [[] for _ in range(count)]
    ready=[r for r in rows if r["contact"] is not None]
    xy=ground([r["contact"] for r in ready],scene["K"],scene["up"]) if ready else np.empty((0,2))
    by_row={id(r):g for r,g in zip(ready,xy)}
    if "view_scale" in scene:
        scale=scene["view_scale"]
        origin=np.array(scene["view_origin"])
    else:
        scale=1.
        origin=np.zeros(2)
    last={}
    for row in rows:
        i,t = row["id"],row["frame"]
        projected=by_row.get(id(row))
        move=None
        previous=last.get(i)
        if projected is not None and np.isfinite(projected).all() and np.linalg.norm(projected)<=20:
            if previous and 0<t-previous[0]<=2:
                d=projected-previous[1]
                # Direction of motion only, not car-body heading during reversing.
                move=float(np.arctan2(d[0],d[1])) if np.linalg.norm(d)>.025 else None
                status="moving" if move is not None else "stationary"
            else:
                status="unknown"
            loc=np.round(projected,4).tolist()
            last[i]=(t,projected)
            pos=np.rint(projected*[scale,-scale]+origin).astype(int)
            screen=pos.tolist() if 0<=pos[0]<480 and 0<=pos[1]<450 else None
        else:
            move,loc,screen,status=None,None,None,"unknown"
        by_frame[t].append([i,[round(x,1) for x in row["box"]],row["contact"],
                            loc,screen,None if move is None else round(move,4),status])
    return by_frame


def demo(raw, frames, background, start, temp):
    cap=cv.VideoCapture(str(raw))
    writer=cv.VideoWriter(str(temp),cv.VideoWriter_fourcc(*"mp4v"),8,(960,480))
    if not writer.isOpened():
        raise OSError("Could not start simulation video")
    trail=defaultdict(lambda:deque(maxlen=12))
    frame0=round(start*FPS)
    try:
        for i in range(frame0,min(frame0+36,len(frames))):
            image=read_at(cap,i)
            image=cv.copyMakeBorder(image,90,90,0,0,cv.BORDER_CONSTANT,value=(25,29,34))
            model=background.copy()
            for row in frames[i]:
                ident,box,contact,loc,p,angle,status=row
                color=(76,205,244) if status=="moving" else (94,190,133)
                if status=="unknown":
                    color=(166,167,171)
                x1,y1,x2,y2=np.rint(box).astype(int)
                cv.rectangle(image,(x1,y1+90),(x2,y2+90),color,1)
                cv.putText(image,str(ident),(x1,y1+87),cv.FONT_HERSHEY_SIMPLEX,.38,color,1,cv.LINE_AA)
                if contact:
                    x,y=np.rint(contact).astype(int)
                    cv.circle(image,(x,y+90),3,color,-1)
                if not p:
                    continue
                recent=trail[ident]
                if recent and i-recent[-1][0]>1:
                    recent.clear()
                recent.append((i,p))
                if len(recent)>=2:
                    cv.polylines(model,[np.asarray([z[1] for z in recent],np.int32)],False,color,1,cv.LINE_AA)
                points=np.float32([[0,-9],[4,-3],[4,5],[-4,5],[-4,-3]])
                t=angle or 0.
                T=np.array([[np.cos(t),np.sin(t)],[-np.sin(t),np.cos(t)]])
                cv.fillPoly(model,[np.round(points@T+p).astype(np.int32)],color)
                cv.putText(model,str(ident),(p[0]+5,p[1]),cv.FONT_HERSHEY_SIMPLEX,.33,color,1,cv.LINE_AA)
            cv.putText(image,f"CCTV | source t={i/FPS:0.1f}s | 2 sampled frames/s",(12,41),
                       cv.FONT_HERSHEY_SIMPLEX,.57,(222,233,239),1,cv.LINE_AA)
            cv.putText(image,"Held samples | boxes and lower-mask contact proxies",(12,425),
                       cv.FONT_HERSHEY_SIMPLEX,.43,(163,185,200),1,cv.LINE_AA)
            canvas=np.hstack((image,model))
            canvas=cv.copyMakeBorder(canvas,15,15,0,0,cv.BORDER_CONSTANT,value=(17,20,24))
            for _ in range(4):
                writer.write(canvas)
    finally:
        cap.release()
        writer.release()


def run(args):
    metrics=load(args.assessment/"metrics.json")
    name=args.output
    name.mkdir(parents=True,exist_ok=False)
    rows=defaultdict(list)
    with (args.tracks/"observations.jsonl").open(encoding="utf8") as handle:
        import json
        for item in handle:
            row=json.loads(item)
            rows[row["tile"]].append(row)
    report={}
    data={}
    for tile in VIEWS:
        target=name/tile
        target.mkdir()
        src=args.assessment/tile
        scene=load(src/"val2"/"scene.json")
        raw=args.tracks/f"{tile}-raw.mp4"
        encode(raw,target/"sampled-cctv.mp4")
        frames=data_for_playback(rows[tile],scene,metrics["tracking"]["sampled_frames"])
        candidate_files=("calibration.png","trajectories.png","floor-hypotheses.png","topview-candidate.png","relative-cloud.ply")
        for file in candidate_files:
            take=src/"val2"/file
            if take.is_file():
                (target/file).write_bytes(take.read_bytes())
        recent=[load(x/"motion.json") for x in src.iterdir() if x.is_dir()]
        start=choose_scene(recent)
        from assess import read_image
        top=target/"topview-candidate.png"
        if top.is_file():
            demo(raw,frames,read_image(top),start,target/"demo-work.mp4")
            encode(target/"demo-work.mp4",target/"simultaneous-demo.mp4")
            (target/"demo-work.mp4").unlink()
        verdict=metrics["views"][tile]["F_fusion_gate"]
        data[tile]={"scene":scene,"frames":frames,"demoStart":start,
                    "state":verdict["state"],"checks":verdict["checks"]}
        status_count={v:sum(row[-1]==v for rows in frames for row in rows)
                      for v in ("moving","stationary","unknown")}
        report[tile]={"demo_start_seconds":float(start),"demo_available":top.is_file(),
                      "projected_contact_observations":sum(row[3] is not None for rows in frames for row in rows),
                      "moving_stationary_proxy_unknown_counts":status_count}
        print(f"{tile} | sampled video and experimental playback ready",flush=True)
    save(name/"playback-metrics.json",report)
    page=Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    import json
    (name/"viewer.html").write_text(page.replace("/*STUDY_DATA*/",json.dumps(
        data,separators=(",",":"),allow_nan=False).replace("<","\\u003c")),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("tracks","assessment","output"):
        p.add_argument(name,type=Path)
    run(p.parse_args())
