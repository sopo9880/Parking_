"""Create private review materials and a separated, footage-free report bundle."""
import argparse
from collections import Counter
from pathlib import Path
import shutil

import cv2 as cv
import numpy as np

from deliver83 import draw_model, heading, mark_camera, obj, project
from frames82 import VIEWS, save
from observe83 import checksum, load, stream
from playback import encode
from features85 import RULE


def mesh_audit(base,out,models):
    audit={}
    for cam,model in zip(VIEWS,models,strict=True):
        prior=base/f"{cam}-functional.obj"
        groups=Counter()
        group=None
        lines=prior.read_text(encoding="utf-8").splitlines()
        for line in lines:
            if line.startswith("g "):
                group=line[2:].strip()
                groups.setdefault(group,0)
            elif line.startswith("f "):
                groups[group]+=1
        asset=out/f"{cam}-functional.obj"
        obj(asset,model)
        regenerated=asset.read_text(encoding="utf-8").splitlines()
        header=["# Parking Reality View study 85",
                "# Geometry provenance: study 84 progressive map, publication base 3385b7b",
                "# Unit: panel-normalized; independent camera; physical calibration UNKNOWN",
                f"# Generation settings: rectified panel 480x270; map version {model['version']}; ticks {model['window']}",
                f"# Study 85 detector preset: {RULE['detector']['imgsz']}px; conf {RULE['detector']['confidence']}; NMS IoU {RULE['detector']['nms_iou']}; FP16 batch12",
                "# Untextured research asset; no CCTV imagery; no invented wall or column faces"]
        asset.write_text("\n".join(header+[line for line in regenerated if not line.startswith("#")])+"\n",encoding="utf-8")
        audit[cam]={"prior_header":lines[0],"prior_sha256":checksum(prior),"faces_per_group":groups,
            "r85_faces":sum(line.startswith("f ") for line in regenerated)}
    return audit


def markup(dest,template,payload):
    import json
    data=json.dumps(payload,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<","\\u003c")
    dest.write_text(template.replace("__PAYLOAD__",data),encoding="utf-8")


def local_and_public(a):
    a.public.mkdir(parents=True,exist_ok=True)
    private=a.root/"viewer"
    private.mkdir(exist_ok=True)
    run=a.root/"association-audited"
    models=[load(a.r84/"viewer"/cam/"progressive-final.json") for cam in VIEWS]
    audit=mesh_audit(a.base,a.public,models)
    save(a.root/"published-mesh-audit.json",audit)
    source=[list(stream(a.r83/"observations"/f"{cam}.jsonl")) for cam in VIEWS]
    timeline=list(stream(run/"timeline.jsonl"))
    diagnostics=load(run/"review-diagnostics.json")
    held=[r for r in diagnostics if any(l<=r["frame"]<h for l,h in RULE["timeline"]["holdout"])]
    ranked=sorted(held,key=lambda r:r["scores"]["appearance"],reverse=True)
    review=[]
    used=set()
    for r in ranked:
        key=tuple(map(tuple,r["locals"]))
        if key not in used:
            review.append(r)
            used.add(key)
    # Preserve diversity across direction pairs in the queue, plus the strongest overall candidate.
    queue=[review[0]]
    for k in ((0,1),(0,2),(1,2)):
        pool=[r for r in review if tuple(p[0] for p in r["locals"])==k]
        queue.extend(pool[:8])
    queue=list({(r["frame"],tuple(map(tuple,r["locals"]))):r for r in queue}.values())
    selected=queue[0]["frame"]
    media=[]
    for cam in VIEWS:
        dest=private/f"{cam}-cctv.mp4"
        if not dest.exists():
            shutil.copyfile(a.r83/"reality-view"/cam/"cctv.mp4",dest)
        media.append(dest.name)
    if (a.r84/"viewer"/"review").is_dir():
        shutil.copytree(a.r84/"viewer"/"review",private/"review",dirs_exist_ok=True)
    template=Path(__file__).with_name("view85.html").read_text(encoding="utf-8-sig")
    aliases={}
    def anonymize(c,i):
        if (c,i) not in aliases:
            aliases[c,i]=len(aliases)+1
        return aliases[c,i]
    def row(t,share):
        r=timeline[t]
        ids={tuple(v["local"]):v for v in r["track_status"]}
        cam_rows=[]
        for k,deck in enumerate(source):
            vehicles=[]
            for group in ("observed","estimated","unknown"):
                for item in deck[t]["C"][group]:
                    i=item["id"]
                    x,y=item["contact"]
                    box=item["box"]
                    identifier=anonymize(k,i) if share else i
                    st=ids.get((k,i),{})
                    vehicles.append([identifier,x,y,box[2]-box[0],box[3]-box[1],*item["velocity_px_s"],
                        group,"" if share else st.get("global_id",""),item["class"],item["confidence"],
                        None if share else item.get("rgb"),None if share else box])
            cam_rows.append(vehicles)
        scope={k:r[k] for k in ("local_direct","local_confirmed","local_estimated","methods","candidate_links")}
        scope["unknown"]=sum(v["state"] in ("UNKNOWN","CONFLICTED") for v in ids.values())
        return [t,scope,cam_rows]
    map_display=[{k:g[k] for k in ("unknown","floor","road","parking","lines")} for g in models]
    markup(private/"index.html",template,{"frames":[row(t,False) for t in range(len(timeline))],
        "private":True,"maps":map_display,"videos":media,"candidates":queue})
    lo,hi=selected-12,selected+24
    pub_frames=[row(t,True) for t in range(lo,hi)]
    pub_candidate=queue[0]|{"locals":[[c,anonymize(c,i)] for c,i in queue[0]["locals"]]}
    pub_candidate.pop("gates_passed",None)
    # The clip retains an independent public-safe alias set and scores, never a source still or crop.
    markup(a.public/"reality-view.html",template,{"frames":pub_frames,"maps":map_display,"private":False,
        "candidates":[pub_candidate]})
    caps=[cv.VideoCapture(str(private/f)) for f in media]
    for cap in caps:
        cap.set(cv.CAP_PROP_POS_FRAMES,lo)
    tmp_public=a.root/"demo-public-work.mp4"
    tmp_local=a.root/"demo-local-work.mp4"
    writers=[cv.VideoWriter(str(f),cv.VideoWriter_fourcc(*"mp4v"),8,(1440,h))
             for f,h in ((tmp_public,300),(tmp_local,600))]
    if not all(w.isOpened() for w in writers):
        raise RuntimeError("Cannot create three-camera demo")
    try:
        for t in range(lo,hi):
            top=[]
            middle=[]
            for c,(m,deck,cap) in enumerate(zip(models,source,caps,strict=True)):
                ok,image=cap.read()
                if not ok:
                    raise OSError("Lost local synchronized frame")
                d=deck[t]["C"]
                angle=.12+(t-lo)*.009
                orig=draw_model(m,d,angle,{})
                share={k:[v|{"id":anonymize(c,v["id"]),"rgb":None} for v in d[k]] for k in
                       ("observed","estimated","unknown","exit_candidates")}
                map_im=draw_model(m,share,angle,{})
                inspection=dict(queue[0]["locals"]).get(c)
                if abs(t-selected)<=2 and inspection is not None:
                    for v in d["observed"]:
                        if v["id"]==inspection:
                            px,py=project(v["contact"],angle,height=12)
                            cv.circle(map_im,(px,py),13,(100,195,255),2,cv.LINE_AA)
                            px,py=project(v["contact"],angle,height=12)
                            cv.circle(orig,(px,py),13,(100,195,255),2,cv.LINE_AA)
                if c==0:
                    suffix=f" | UNKNOWN match | sum {timeline[t]['methods']['A_sum']}"
                else:
                    suffix=""
                top.append(heading(mark_camera(image,d),f"Local CCTV {c+1} | monitor time {t/2:.1f}s"))
                middle.append((heading(map_im,f"Functional view {c+1}{suffix}"),
                               heading(orig,f"Functional view {c+1}{suffix}")))
            for _ in range(4):
                writers[0].write(np.hstack([q[0] for q in middle]))
                writers[1].write(np.vstack([np.hstack(top),np.hstack([q[1] for q in middle])]))
    finally:
        for w in writers:
            w.release()
        for cap in caps:
            cap.release()
    encode(tmp_public,a.public/"multi-camera-research-demo.mp4")
    encode(tmp_local,private/"cctv-and-3d-local.mp4")
    save(a.root/"delivery.json",{"review_pairs":len(queue),"demo_ticks":[lo,hi],"selected_tick":selected,
        "note":"Field example is below the association gate. No triplet merge, label, or claimed true match."})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","r83","r84","base","public"):
        p.add_argument(n,type=Path)
    local_and_public(p.parse_args())
