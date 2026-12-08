"""Render actual as-of map snapshots and fixed-camera 3D playback without future state."""
import argparse
from bisect import bisect_right
import json
from pathlib import Path
import shutil

import cv2 as cv
import numpy as np

from deliver83 import draw_model,heading,mark_camera,obj,pack
from frames82 import VIEWS,image_write,save
from learner84 import RULE,W,H,ACTIVE
from observe83 import load,stream
from playback import encode
from space83 import footprint


GROUPS=("observed","estimated","unknown","exit_candidates")


def model(snapshot):
    elements=snapshot["elements"]
    f=[e["geometry"] for e in elements if e["type"]=="VISIBLE_FLOOR" and e["state"] in ACTIVE]
    unknown=np.ones((H,W),bool)
    for a,b,c,d in f:
        unknown[b:d,a:c]=False
    unmatched=[]
    for y in range(0,H,24):
        for x in range(0,W,24):
            a=(slice(y,min(H,y+24)),slice(x,min(W,x+24)))
            if unknown[a].mean()>=.63:
                unmatched.append([x,y,min(W,x+24),min(H,y+24)])
    parking=[]
    for e in elements:
        if e["type"]!="PARK" or e["state"] in ("RETIRED","UNKNOWN"):
            continue
        b=e["geometry"]
        s={"id":int(e["id"].split("-")[-1]),"center":e["center"],"kind":e["state"],"confidence":e["confidence"],
           "marking":False,"visual_axis_rad":None,"box_width":max(12,b[2]-b[0]),"vehicle_bbox_proxy":b,
           "space_id":e["id"],"first":e["first"],"last":e["last"],"evidence":e["evidence"],
           "distinct_evidence_events":e["distinct_evidence_events"]}
        s["polygon"]=footprint(s)
        parking.append(s)
    node={e["id"]:e for e in elements if e["type"]=="ROUTE" and e["state"] in ACTIVE}
    keys={key:i for i,key in enumerate(node)}
    lanes=[{"id":idx,"center":node[key]["center"]} for key,idx in keys.items()]
    edges=[]
    for e in elements:
        if e["type"]=="LINK" and e["state"] in ACTIVE and all(x in keys for x in e["members"]):
            a,b=e["members"]
            edges.append({"from":keys[a],"to":keys[b]})
    trail=[]
    for pt in node.values():
        x,y=pt["center"]
        trail.append([max(0,x-8),max(0,y-8),min(W,x+8),min(H,y+8)])
    return {"window":[0,snapshot["tick"]],"version":snapshot["version"],"floor":f,"road":trail,
        "wall":[],"column":[],"occlusion":[e["geometry"] for e in elements if e["type"]=="OCCLUSION" and e["state"] in ACTIVE],
        "unknown":unmatched,"unknown_fraction":float(unknown.mean()),"parking":parking,"lanes":lanes,"edges":edges,
        "lines":[{"points":e["geometry"]} for e in elements if e["type"]=="LINE" and e["state"] in ACTIVE],
        "connections":[],"neighbors":[]}


def current_asset(models,tick):
    catalog=[r["window"][1] for r in models]
    n=max(0,bisect_right(catalog,tick)-1)
    return models[n]


def geometry_for_render(modes,tick,states):
    output={}
    for group,items in modes.items():
        batch=[]
        for r in items:
            z={**r}
            p=np.asarray(r["contact"])
            key=r["id"]
            previous=states.get(key)
            threshold=max(16,(r["box"][2]-r["box"][0])*.62)
            if group=="observed":
                world=p.copy()
                velocity=np.asarray(r["velocity_px_s"])
                if previous and previous[0]==tick-1 and np.linalg.norm(p-previous[1])<threshold:
                    factor=.26 if r["motion"]=="PARKED" else .79
                    world=previous[1]*(1-factor)+p*factor
                    old=previous[2]
                    if (np.linalg.norm(old)>3 and np.linalg.norm(velocity)>3 and np.dot(old,velocity)>0):
                        velocity=.56*velocity+.44*old
                    else:
                        velocity*=0
                else:
                    velocity*=0
                states[key]=(tick,world,velocity)
                z["contact"]=world.tolist()
                z["velocity_px_s"]=velocity.tolist()
            else:
                z["velocity_px_s"]=[0,0]
                if previous:
                    z["contact"]=previous[1].tolist()
            batch.append(z)
        output[group]=batch
    return output


def read_at(cap,t):
    cap.set(cv.CAP_PROP_POS_FRAMES,t)
    ok,im=cap.read()
    if not ok:
        raise OSError(f"Missing video frame {t}")
    return im


def make_writer(folder,name,width):
    raw=folder/f"{name}-working.mp4"
    writer=cv.VideoWriter(str(raw),cv.VideoWriter_fourcc(*"mp4v"),8,(width,300))
    if not writer.isOpened():
        raise OSError(f"Unable to encode {name}")
    return raw,writer


def finalize(folder,name,writer,raw):
    writer.release()
    encode(raw,folder/f"{name}.mp4")
    raw.unlink()


def capture_stage(cap,folder,rows,models):
    snapshots=folder/"snapshots"
    snapshots.mkdir()
    raw,clip=make_writer(folder,"map-learning",960)
    for tick in RULE["checkpoints_ticks"]:
        geometry=current_asset(models,tick)
        paused={g:[] for g in GROUPS}
        scene=draw_model(geometry,paused,-.37,{})
        real=read_at(cap,tick)
        label=f"As of {tick/2:.1f}s | map v{geometry['version']} | {len(geometry['parking'])} park candidates"
        both=np.hstack((heading(real,f"Original panel | {tick/2:.1f}s"),heading(scene,label)))
        image_write(snapshots/f"t-{tick:04}.png",both)
        for _ in range(12):
            clip.write(both)
    finalize(folder,"map-learning",clip,raw)
    chosen=max(range(1300,2380,8),key=lambda t:sum(sum(z["state"]=="MOVING" for z in r["modes"]["A"]["observed"])+
                             len(r["modes"]["A"]["estimated"]) for r in rows[t:t+40]))
    arrays={k:{} for k in ("A","C","D")}
    for r in rows:
        for k in arrays:
            got=geometry_for_render(r["modes"][k],r["frame"],arrays[k])
            r.setdefault("render",{})[k]=got
    raw,clip=make_writer(folder,"synchronized",960)
    for t in range(chosen,chosen+40):
        geometry=current_asset(models,t)
        state=rows[t]["render"]["A"]
        raw_cctv=mark_camera(read_at(cap,t),rows[t]["modes"]["A"])
        scene=draw_model(geometry,state,-.37,{})
        frame=np.hstack((heading(raw_cctv,f"CCTV {t/2:.1f}s | detector {rows[t]['direct']}"),
            heading(scene,f"Functional v{geometry['version']} | observed {len(state['observed'])} | inferred {len(state['estimated'])}")))
        if t==chosen+5:
            image_write(folder/"camera-vs-map.png",frame)
        for _ in range(4):
            clip.write(frame)
    finalize(folder,"synchronized",clip,raw)
    raw,clip=make_writer(folder,"rotation",480)
    for i in range(80):
        scene=draw_model(current_asset(models,chosen+5),rows[chosen+5]["render"]["A"],-.55+2*np.pi*i/80,{})
        clip.write(heading(scene,f"Camera-local graph | map v{current_asset(models,chosen+5)['version']}"))
    finalize(folder,"rotation",clip,raw)
    return chosen


def enrich_frames(rows):
    output=[]
    for row in rows:
        all_modes={}
        for key in ("A","C","D"):
            a=row["modes"][key]
            b=row["render"][key]
            for g in GROUPS:
                if len(a[g])!=len(b[g]):
                    raise ValueError("Visual layer changed entity membership")
            all_modes[key]=[[pack(v)+[sv["contact"],sv["velocity_px_s"]] for v,sv in zip(a[g],b[g],strict=True)] for g in GROUPS]
        output.append({"direct":row["direct"],**all_modes})
    return output


def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    bundle={}
    for tile in VIEWS:
        folder=a.output/tile
        folder.mkdir()
        source=a.r83/"reality-view"/tile/"cctv.mp4"
        shutil.copyfile(source,folder/"cctv.mp4")
        rows=list(stream(a.root/"replay"/tile/"operational.jsonl"))
        assets=[model(x) for x in load(a.root/"replay"/tile/"checkpoints.json")]
        obj(folder/"progressive-final.obj",assets[-1])
        save(folder/"progressive-final.json",assets[-1])
        cap=cv.VideoCapture(str(source))
        try:
            demo=capture_stage(cap,folder,rows,assets)
        finally:
            cap.release()
        journal=load(a.root/"replay"/tile/"journal.json")
        bundle[tile]={"assets":assets,"rows":enrich_frames(rows),"demo":demo,
          "events":[{k:e[k] for k in ("version","id","tick","to","reason","evidence_events")} for e in journal if e["id"].startswith(("PARK","LINK")) and e["to"] in ("CANDIDATE","SUPPORTED","STABLE")]}
        print(tile,"map preview, 20 second synchronized CCTV, 10 second rotation",flush=True)
    template=Path(__file__).with_name("viewer84.html").read_text(encoding="utf-8")
    (a.output/"index.html").write_text(template.replace("__PAYLOAD__",json.dumps(bundle,separators=(",",":"))),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","r83","output"):
        p.add_argument(n,type=Path)
    main(p.parse_args())
