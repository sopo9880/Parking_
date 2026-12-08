"""Generate functional 3D assets and synchronized local replays."""
import argparse
import json
from pathlib import Path
import shutil

import cv2 as cv
import numpy as np

from evaluate83 import masks,occupy
from frames82 import VIEWS,image_write,save
from observe83 import load,stream
from playback import encode
from space83 import W,H

CELL=15
GROUPS=("observed","estimated","unknown","exit_candidates")
SIZES={"floor":.0,"wall":.055,"column":.085}
HUES={"floor":(145,116,81),"wall":(139,134,123),"column":(151,147,145),
      "road":(180,135,54),"UNKNOWN":(83,66,62)}


def quantize(mask,threshold):
    cells=[]
    for y in range(0,H,CELL):
        for x in range(0,W,CELL):
            block=mask[y:y+CELL,x:x+CELL]
            if block.mean()>=threshold:
                cells.append([x,y,min(W,x+CELL),min(H,y+CELL)])
    return cells


def asset(folder):
    graph=load(folder/"graph.json")
    m=masks(folder)
    cells={k:quantize(m[k],.42 if k!="unknown" else .58) for k in ("observed_floor","motion","wall","column","unknown")}
    return {"floor":cells["observed_floor"],"road":cells["motion"],"unknown":cells["unknown"],
      "wall":cells["wall"],"column":cells["column"],"parking":graph["slots"],"lanes":graph["lane_nodes"],
      "edges":graph["directed_lane_edges"],"connections":graph["slot_lane_links"],"lines":graph["line_segments"],
      "neighbors":graph["slot_neighbors"],"unknown_fraction":graph["unknown_fraction"],"window":graph["sample_tick_range"]}


def obj(objfile,model):
    lines=["# Parking Reality View 83"," # camera-local panel coordinates with arbitrary visual heights".strip(),
       "# observed floor, wall and column evidence and inferred route and parking polygons"]
    total=1
    def face(points,h):
        nonlocal total
        lines.extend(f"v {(x-240)/480:.6f} {h:.5f} {(y-135)/270:.6f}" for x,y in points)
        lines.append("f "+" ".join(str(i) for i in range(total,total+len(points))))
        total+=len(points)
    for key,h in (("floor",0),("wall",.055),("column",.085),("road",.002)):
        lines.append(f"g {key}")
        for x,y,u,v in model[key]:
            pts=[(x,y),(u,y),(u,v),(x,v)]
            face(pts,h)
            if h>=.05:
                for p,q in zip(pts,pts[1:]+pts[:1]):
                    lines.extend([f"v {(p[0]-240)/480:.6f} 0 {(p[1]-135)/270:.6f}",
                                  f"v {(q[0]-240)/480:.6f} 0 {(q[1]-135)/270:.6f}"])
                    lines.extend([f"v {(q[0]-240)/480:.6f} {h:.5f} {(q[1]-135)/270:.6f}",
                                  f"v {(p[0]-240)/480:.6f} {h:.5f} {(p[1]-135)/270:.6f}"])
                    lines.append(f"f {total} {total+1} {total+2} {total+3}")
                    total+=4
    for slot in model["parking"]:
        lines.append(f"g {slot['kind']}_{slot['id']+1}")
        face(slot["polygon"],.004)
    objfile.write_text("\n".join(lines)+"\n",encoding="utf-8")


def project(pt,angle,elevation=0.58,height=0):
    x,y=np.asarray(pt)-[240,135]
    a,b=np.cos(angle),np.sin(angle)
    return (int(240+x*.76*a-y*.76*b),int(132+(x*b+y*a)*elevation-height))


def poly2(im,points,angle,color,height=0,fill=False):
    p=np.asarray([project(q,angle,height=height) for q in points],np.int32)
    if fill:
        cv.fillConvexPoly(im,p,color,cv.LINE_AA)
    else:
        cv.polylines(im,[p],True,color,1,cv.LINE_AA)


def draw_model(model,data,angle,occupancy):
    canvas=np.full((H,W,3),(32,24,19),np.uint8)
    for key in ("unknown","floor","road","wall","column"):
        for a,b,c,d in model[key]:
            pts=[(a,b),(c,b),(c,d),(a,d)]
            h=15 if key=="column" else 9 if key=="wall" else 0
            if h:
                poly2(canvas,pts,angle,(88,76,65),fill=True)
                for p,q in zip(pts,pts[1:]+pts[:1]):
                    face=np.array([project(p,angle),project(q,angle),project(q,angle,height=h),project(p,angle,height=h)])
                    cv.fillConvexPoly(canvas,face,(119,111,101),cv.LINE_AA)
            poly2(canvas,pts,angle,HUES["UNKNOWN" if key=="unknown" else key],height=h,fill=key!="unknown")
    for p in model["parking"]:
        state=occupancy.get(p["id"],"UNKNOWN")
        c=(89,214,163) if state=="OBSERVED_OCCUPIED" else (107,178,241) if state=="ESTIMATED_OCCUPIED" else (157,138,129)
        poly2(canvas,p["polygon"],angle,c,height=2)
    for line in model["lines"]:
        x1,y1,x2,y2=line["points"]
        cv.line(canvas,project([x1,y1],angle),project([x2,y2],angle),(114,212,226),1,cv.LINE_AA)
    for index,key in reversed(list(enumerate(GROUPS))):
        for v in data[key]:
            a,b,c,d=v["box"]
            loc=np.asarray(v["contact"])
            length=max(8,min(34,(d-b)*.55))
            wide=max(7,min(30,(c-a)*.36))
            motion=np.asarray(v["velocity_px_s"])
            direction=np.arctan2(motion[1],motion[0]) if np.linalg.norm(motion)>5 else 0
            base=cv.boxPoints((tuple(loc),(wide,length),float(np.rad2deg(direction))))
            hue=(172,209,217) if index==0 else (71,158,247) if index==1 else (171,160,169) if index==2 else (130,130,246)
            rgb=v.get("rgb")
            if rgb and index==0:
                hue=tuple(int((pixel+90)*.64) for pixel in rgb[::-1])
            poly2(canvas,base,angle,hue,height=12,fill=index==0)
            for p in base:
                cv.line(canvas,project(p,angle),project(p,angle,height=12),hue,1,cv.LINE_AA)
            px,py=project(loc,angle,height=13)
            cv.putText(canvas,f"{v['id']}",(px,py),cv.FONT_HERSHEY_SIMPLEX,.33,(235,237,239),1,cv.LINE_AA)
    return canvas


def camera_frame(cap,t):
    cap.set(cv.CAP_PROP_POS_FRAMES,t)
    ok,im=cap.read()
    if not ok:
        raise OSError(f"Cannot read source frame {t}")
    return im


def mark_camera(im,state):
    for v in state["observed"]:
        a,b,c,d=np.rint(v["box"]).astype(int)
        cv.rectangle(im,(a,b),(c,d),(222,219,113),1,cv.LINE_AA)
        cv.putText(im,f"#{v['id']}",(a,max(9,b-3)),cv.FONT_HERSHEY_SIMPLEX,.35,(198,240,240),1,cv.LINE_AA)
    return im


def heading(image,label):
    canvas=cv.copyMakeBorder(image,0,30,0,0,cv.BORDER_CONSTANT,value=(27,21,16))
    cv.putText(canvas,label,(11,289),cv.FONT_HERSHEY_SIMPLEX,.46,(225,228,231),1,cv.LINE_AA)
    return canvas


def clips(folder,model,replay,t0):
    cctv=cv.VideoCapture(str(folder/"cctv.mp4"))
    def temporary(name,w):
        src=folder/f"{name}.working.mp4"
        writer=cv.VideoWriter(str(src),cv.VideoWriter_fourcc(*"mp4v"),8,(w,300))
        if not writer.isOpened():
            raise OSError("Could not create video")
        return src,writer
    p,a=temporary("synchronized",960)
    q,b=temporary("orbit",480)
    still=None
    try:
        for offset,t in enumerate(range(t0,t0+36)):
            row=replay[t]
            states=row["D"]
            raw=mark_camera(camera_frame(cctv,t),states)
            occ={p["slot"]:p["state"] for p in row["occupancy"]}
            model_image=draw_model(model,states,-.37,occ)
            shown=np.hstack([heading(raw,f"Source {t/2:.1f}s | directly detected {row['direct']}"),
                 heading(model_image,f"Functional | observed {len(states['observed'])} | inferred {len(states['estimated'])} | unknown {len(states['unknown'])}")])
            if offset==6:
                still=shown.copy()
            for _ in range(4):
                a.write(shown)
        row=replay[t0+6]
        occ={s["slot"]:s["state"] for s in row["occupancy"]}
        for i in range(80):
            rotated=draw_model(model,row["D"],-0.55+2*np.pi*i/80,occ)
            b.write(heading(rotated,f"Fixed observation {row['frame']/2:.1f}s | orbit of functional geometry"))
    finally:
        a.release(); b.release(); cctv.release()
    encode(p,folder/"synchronized.mp4")
    encode(q,folder/"orbit.mp4")
    p.unlink();q.unlink()
    image_write(folder/"camera-vs-space.png",still)


def pack(v):
    return [v["id"],v["state"],v["box"],v["contact"],v["class"],v["rgb"],v["confidence"],
            v["last_observed_frame"],v["velocity_px_s"],v["reason"],v["parked_seconds"]]


def main(a):
    a.out.mkdir(parents=True,exist_ok=False)
    bundles={}
    for tile in VIEWS:
        folder=a.out/tile
        folder.mkdir()
        partitions={name:asset(a.maps/tile/name) for name in ("offline","initial")}
        for label,model in partitions.items():
            obj(folder/f"{label}.obj",model)
            save(folder/f"{label}-spatial.json",model)
        shutil.copyfile(a.r82/"viewer-final"/tile/"cctv.mp4",folder/"cctv.mp4")
        for name in ("parking-candidates.png","observed-line-proxies.png","movement.png","dwell.png","witness-mask.png"):
            shutil.copyfile(a.maps/tile/"offline"/name,folder/name)
        timeline=list(stream(a.replay/f"{tile}.jsonl"))
        sample=max(range(1300,2423,6),key=lambda t:sum(sum(v["state"]=="MOVING" for v in r["D"]["observed"])
                           +2*len(r["D"]["estimated"]) for r in timeline[t:t+36]))
        clips(folder,partitions["initial"],timeline,sample)
        counts=load(a.replay/f"{tile}-historical.json")["counts"]
        slots={label:load(a.maps/tile/label/"graph.json") for label in partitions}
        def status(row):
            return {label:{k:[[o["slot"],o["state"],o["vehicle"]] for o in occupy(graph,row[k])]
                            for k in ("C","D")} if label=="offline" or row["frame"]>=graph["sample_tick_range"][1]
                    else {"C":[],"D":[]} for label,graph in slots.items()}
        bundles[tile]={"assets":partitions,"frame":[
                {"direct":r["direct"],"C":[[pack(v) for v in r["C"][g]] for g in GROUPS],
                 "D":[[pack(v) for v in r["D"][g]] for g in GROUPS],
                 "occupancy":status(r)} for r in timeline],
                 "demo":sample,"historical":{x["frame"]:x["truth"] for x in counts}}
        print(f"{tile}: local meshes and clips verified for rendering",flush=True)
    template=Path(__file__).with_name("viewer83.html").read_text(encoding="utf-8")
    (a.out/"index.html").write_text(template.replace("__DATA__",json.dumps(bundles,separators=(",",":"))),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("maps","replay","r82","out"):
        p.add_argument(name,type=Path)
    main(p.parse_args())
