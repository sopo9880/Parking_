"""Inspect observable hypotheses without converting a candidate into an identity."""
import argparse
import sys
import json
from pathlib import Path
from statistics import median

import cv2 as cv
import numpy as np

from observe_joint import BASE
from packet_engine import CAMS,center,iou,width
from source import Source,digest,read,save
sys.path.insert(0,str(BASE/"study-local-sequential"))
from evaluate import restore,aligned_truth,counts,stats,window_match,TIMES
from core import crop


def speed(path):
    return [float(np.linalg.norm(center(b)-center(a))/max(width(a),width(b))/(s-t))
            for (t,a),(s,b) in zip(path,path[1:]) if s>t]


def features(src,event,deadline,native):
    rows=event["path"]
    cam=event["camera"]
    raw=speed(rows)
    turns=0
    dirs=[center(b)-center(a) for (_,a),(_,b) in zip(rows,rows[1:])]
    for a,b in zip(dirs,dirs[1:]):
        if np.linalg.norm(a)>=3 and np.linalg.norm(b)>=3 and a@b<0:
            turns+=1
    luminance=[]
    color=[]
    for t,r in rows[::max(1,len(rows)//5)]:
        cut=crop(src.view(cam,t),r)
        if cut is not None and cut.size:
            luminance.append(float(np.median(cut)))
        if native and t in native[1]:
            im=native[0][native[1][t],CAMS.index(cam)]
            x,y,rr,bb=[int(v) for v in r[:4]]
            patch=im[max(0,y):min(486,bb),max(0,x):min(864,rr)]
            if patch.size:
                color.append(np.median(cv.cvtColor(patch,cv.COLOR_BGR2LAB)[:,:,1:].reshape(-1,2),axis=0))
    first,last=rows[0][1],rows[-1][1]
    mid=max(1,len(raw)//2)
    path_displacement=center(last)-center(first)
    return {"camera":cam,"first_pixel_s":rows[0][0],"path_last_pixel_s":rows[-1][0],
            "last_chain_observation_s":event["last_detection"],"released_s":event["release"],
            "points":len(rows),"age_after_last_chain_s":round(deadline-event["last_detection"],2),
            "first_xy":[round(float(x),1) for x in center(first)],
            "last_xy":[round(float(x),1) for x in center(last)],
            "displacement_xy":[round(float(x),1) for x in path_displacement],
            "width_ratio":round(width(last)/width(first),3),
            "last_box_aspect":round(width(last)/max(1.,last[3]-last[1]),3),
            "gray_patch_median":round(median(luminance),1) if luminance else None,
            "native_chroma_observations":len(color),
            "native_lab_ab_median":np.median(color,axis=0).round(1).tolist() if color else None,
            "relative_velocity_early_late":[round(median(q),2) if q else None for q in (raw[:mid],raw[mid:])],
            "local_direction_reversals":turns,
            "observed_outward": "-1" in event["direction_available"],
            "observed_inward":"1" in event["direction_available"],
            "prior_stationary_s":event["origin"]["before_motion_stationary_s"]}


def same_view(first,second,chains,deadline,lower_bound):
    if first["camera"]!=second["camera"]:
        return None
    cam=first["camera"]
    one={t:r for t,r in chains[cam][first["chain"]] if lower_bound<=t<=deadline}
    two={t:r for t,r in chains[cam][second["chain"]] if lower_bound<=t<=deadline}
    shared=set(one)&set(two)
    clear=sum(float(iou(np.array(one[t][:4]),np.array(two[t][:4])))==0 and
              np.linalg.norm(center(one[t])-center(two[t]))>=.5*max(width(one[t]),width(two[t])) for t in shared)
    return {"same_local_detector_chain":first["chain"]==second["chain"],
            "same_timestamps":len(shared),"simultaneous_separate_detector_boxes":int(clear),
            "visible_separation_veto":bool(clear>=2)}


def compare(first,second,chains,deadline,lower_bound):
    view=same_view(first,second,chains,deadline,lower_bound)
    a,b=first["path"],second["path"]
    overlap=max(0.,min(a[-1][0],b[-1][0])-max(a[0][0],b[0][0]))
    return {"same_camera":view,"observed_overlap_s":round(overlap,2),
            "onset_offset_s":round(b[0][0]-a[0][0],2),
            "last_observation_offset_s":round(second["last_detection"]-first["last_detection"],2),
            "two_panels_directional_loss":all("-1" in x["direction_available"] for x in (first,second)),
            "different_view_compatibility":"UNRESOLVED" if view is None else None,
            "confirmed_cross_camera_identity":None}


def parking_audit(snapshots,chains,statuses):
    start,end=230,325
    result=[]
    for cam in ("bottom_left","bottom_right"):
        candidates=[]
        for event in snapshots[str(end+10)]["events"].values():
            if event["camera"]!=cam or event["last_detection"]<end-1 or event["release"]<end-5:
                continue
            token=event["chain"]
            observations=chains[cam][token]
            at_start=[t for t,_ in observations if start-1<=t<=start]
            bridge=[r for r in statuses[cam][token] if start<=r["t"]<=end]
            candidates.append({"motion_s":event["first_motion"],"release_s":event["release"],
                               "released_by_restart_note":event["release"]<=end,
                               "chain_first_s":observations[0][0],"chain_last_s":observations[-1][0],
                               "has_observations_near_park_time":bool(at_start),
                               "prior_stationary_s":event["origin"]["before_motion_stationary_s"],
                               "bridge_observations":len(bridge),
                               "non_stationary_bridge_links":sum(r["stationary"] is False for r in bridge),
                               "bridge_competing_associations":sum(r["competing"] for r in bridge)})
        spanning=sum(any(start-1<=t<=start for t,_ in seq) and
                     any(end-1<=t<=end for t,_ in seq) for seq in chains[cam].values())
        result.append({"camera":cam,"motion_candidates":candidates,"all_detector_chains_spanning_times":int(spanning)})
    return result


def run(root,local,study8,public):
    p=local/"observations-local.json"
    seal=read(local/"seal.json")
    if digest(p)!=seal["sha256"]:
        raise ValueError("Seal evidence before opening Work")
    data=read(p)
    src=Source(root)
    if data["input"]!=src.fingerprint:
        raise ValueError("Wrong detector cache")
    work,_,_=restore(root)
    journal=read(root/"causal-provisional"/"journal-sealed.json")
    memos={t:note for t,note,_ in journal}
    saved_native=study8/"audit-local.json"
    native=None
    if saved_native.exists() and digest(saved_native)==read(study8/"seal.json")["sha256"]:
        verified=read(saved_native)
        if verified["input"]==src.fingerprint and verified["verified_indices"]:
            native=(np.load(verified["local_panels"],mmap_mode="r"),
                    {float(t):i for t,i in verified["verified_indices"].items()})
    packets=data["snapshots"]
    chains=data["local_chains"]
    rngs=data["protocol"]["case_ranges_post_seal_only"]
    cases=[]
    for i,(lo,hi) in enumerate(rngs,1):
        results=[]
        for t in range(lo,hi+1,5):
            packet=packets[str(t)]
            current=packet["events"]
            decisions=packet["D_decisions"]
            rows=[]
            for row in decisions:
                key=row["candidate"]
                event=current[key]
                others=[]
                for k,other in current.items():
                    if k==key or other["last_detection"]<t-5:
                        continue
                    result=compare(event,other,chains,t,t-5)
                    others.append({"against":k,"camera":other["camera"],**result})
                rows.append({"move":key,"presence":row["presence"],"delta":row["delta"],"reason":row["reason"],
                             **features(src,event,t,native),"candidate_context":others})
            proposals=[r for r in work if r["t"]==t]
            results.append({"packet_s":t,"work_signed":[r["delta"] for r in proposals],
                            "D_signed":[x["delta"] for x in decisions],"Work_note_local":memos[t],
                            "D_source_features":rows,
                            "D_cross_view_possible":sum(h["possible"] for h in packet["cross_hypotheses"])})
        cases.append({"case":i,"range_s":[lo,hi],"packets":results})
    memory=parking_audit(packets,chains,data["chain_status"])
    save(local/"case-details-local.json",{"cases":cases,"memory":memory})

    # Public details retain cues and comparison counts without detector paths or crop pixels.
    sanitized=[]
    for c in cases:
        steps=[]
        for packet in c["packets"]:
            rows=[]
            for row in packet["D_source_features"]:
                contexts=row["candidate_context"]
                rows.append({**{key:value for key,value in row.items() if key not in
                    ("move","presence","candidate_context","first_xy","last_xy")},
                    "recent_other_view_candidates":sum(not x["same_camera"] for x in contexts),
                    "local_separate_box_vetoes":sum(bool(x["same_camera"] and x["same_camera"]["visible_separation_veto"]) for x in contexts),
                    "max_separate_coobserved_frames":max((x["same_camera"]["simultaneous_separate_detector_boxes"]
                        for x in contexts if x["same_camera"]),default=0),
                    "same_chain_continuations":sum(bool(x["same_camera"] and x["same_camera"]["same_local_detector_chain"]) for x in contexts)})
            steps.append({k:v for k,v in packet.items() if k not in ("Work_note_local","D_source_features")} | {"D_cues":rows})
        sanitized.append({"case":c["case"],"range_s":c["range_s"],"packets":steps})
    public.mkdir(parents=True,exist_ok=True)
    (public/"metrics.json").write_text(json.dumps({"cases":sanitized,"parking_memory":memory,
        "confirmed_cross_view_links":None,"actual_vehicle_identity_verified":None,
        "elapsed_replay_s":seal["elapsed_s"]},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("root","local","study8","public"):
        parser.add_argument(key,type=Path)
    run(**vars(parser.parse_args()))
