"""Replay evidence at equal pixels and sealed scope, without reading human counts."""
import argparse
from collections import Counter as Counts
import hashlib
import json
from math import dist
from itertools import combinations
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from delta import Counter
from events import ShortEvidence,box_iou,RULE
from field import CAMS,save


MODES={"2Hz":15,"5Hz":6,"10Hz":3,"2Hz_plus_motion":3}
SAMPLED_STATES=("PARKED","POSITION_LEFT","FOV_EXIT","SCOPE_ENTRY","SCOPE_EXIT","OCCLUDED","UNKNOWN")


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def activity(raw):
    d,f,luma,jitter=raw.T
    return ((d>=.025)|(f>=.04))&(luma<=10)&(jitter<=1.5)


def episodes(flag):
    split=[]
    begin=last=None
    for i,state in enumerate(flag):
        if state:
            if begin is None or i-last>8:
                if begin is not None and last-begin>=2:
                    split.append([begin,last])
                begin=i
            last=i
    if begin is not None and last-begin>=2:
        split.append([begin,last])
    return split


def cross_candidates(traces):
    allowed={"FOV_EXIT","POSITION_LEFT","FIRST_SEEN","MOVING"}
    candidates=[]
    for a,b in combinations([e for e in traces if e["state"] in allowed],2):
        if a["camera"]==b["camera"] or abs(a["time"]-b["time"])>1.5 or a["time"]<.5 or b["time"]<.5:
            continue
        # Short event appearance is a similarity proxy. Local motion axes are never compared as world axes.
        color=dist(a["tone"],b["tone"])
        speed_gap=abs(float(np.linalg.norm(a["local_velocity"]))-float(np.linalg.norm(b["local_velocity"])))
        if color<=50 and speed_gap<=40:
            candidates.append({"pair":[a["camera"],b["camera"]],"events":[a["state"],b["state"]],
                 "display_clock_gap":round(abs(a["time"]-b["time"]),3),"tone_diff":round(color,2),
                 "local_speed_norm_gap_px_s":round(speed_gap,2),"scope":"UNVERIFIED","accepted_as_same_event":False})
    return candidates


def run(a):
    cv.setNumThreads(2)
    a.out.mkdir(parents=True,exist_ok=True)
    cases=read(a.native/"schedule-local.json")
    priority=read(a.delta/"field"/"fov-candidates.json")
    archived={c:read(a.r86/"event-replay"/f"{c}-journal.json")["events"] for c in CAMS}
    metrics={k:{"emitted":Counts(),"state_rows":Counts(),"processed_camera_samples":0,"elapsed_s":0.} for k in MODES}
    windows=[]
    audit=[]
    native_summaries=[]
    for n,case in enumerate(cases):
        with np.load(a.native/f"clip-{n:02}.npz") as pixels:
            gray=pixels["gray"]
            flow=pixels["flow"]
        page=read(a.native/f"clip-{n:02}.json")
        native_on=np.stack([activity(flow[:,j]) for j in range(3)],axis=1)
        native_summaries.append({"native_active_panels_ticks":[int(x) for x in native_on.sum(axis=0)],
            "motion_only_episodes":[len(episodes(native_on[:,j])) for j in range(3)],
            "nuisance_proxy_ticks":int(np.count_nonzero((flow[:,:,2]>10)|(flow[:,:,3]>1.5)))})
        scene={}
        for k,stride in MODES.items():
            window_count=Counter(RULE["seed"])
            engines=[ShortEvidence(cam,counter=window_count,episode_prefix=f"clip-{n}") for cam in CAMS]
            starts=perf_counter()
            recent=np.full(3,-99,dtype=int)
            for t in range(360):
                recent=np.where(native_on[t],t,recent)
                if t%stride:
                    continue
                for j,engine in enumerate(engines):
                    if k=="2Hz_plus_motion" and t%15 and t-recent[j]>8:
                        continue
                    counts=metrics[k]
                    counts["processed_camera_samples"]+=1
                    nuisance=bool(flow[t,j,2]>10 or flow[t,j,3]>1.5)
                    counts["state_rows"].update(engine.step(t/30,page[t//3][j],gray[t//3,j],nuisance))
            metrics[k]["elapsed_s"]+=perf_counter()-starts
            states=sorted([event for eng in engines for event in eng.history],key=lambda x:x["time"])
            metrics[k]["emitted"].update(q["state"] for q in states)
            if window_count.current!=RULE["seed"]:
                raise ValueError("Counter moved without a validated field boundary")
            scene[k]=states
        same_event=cross_candidates(scene["10Hz"])
        if n<len(priority):
            expected=priority[n]
            desired=expected["tick"]/2-case["start"]
            box=expected["start_box"] if expected["proposal"]=="IN" else expected["end_box"]
            active={}
            for m,st in scene.items():
                signal=[x for x in st if x["camera"]==expected["camera"] and abs(x["time"]-desired)<=2.0 and box_iou(x["box"],box)>=.18]
                active[m]=sorted({q["state"] for q in signal})
            audit.append({"case":n+1,"edge":expected["edge"],"direction":expected["proposal"],"camera":expected["camera"],
                "local_states_near_prior_box":active,"actual_scope_crossing":"UNVERIFIED"})
        comparison=Counts()
        for cam,timeline in archived.items():
            for q in timeline:
                if case["start"]<=q["tick"]/2<case["start"]+12:
                    comparison[q["event"]]+=1
        windows.append({"case":n,"record":case,"branches":scene,"pair_proxies":same_event,"archived_R86_states":comparison})
    result={"field_clip_modes":metrics,"native_visual_only":{"windows":len(native_summaries),
        "motion_episodes":sum(sum(q["motion_only_episodes"]) for q in native_summaries),
        "proxy_nuisance_camera_ticks":sum(q["nuisance_proxy_ticks"] for q in native_summaries),
        "physical_behaviors_can_be_inferred_from_pixel_motion_only":False},
       "field_edge_case_audit":audit,"cross_camera_research":{"proxy_pair_rows":sum(len(z["pair_proxies"]) for z in windows),
          "deduplicated_physical_events":0,"clock_offset_and_connection":None},
       "field_windows":len(windows),"verified_scope_entries":0,"verified_scope_exits":0,
       "field_unverified_scope_count_unchanged":RULE["seed"],
       "archived_R86_mode_proxy_counts_over_windows":sum((z["archived_R86_states"] for z in windows),Counts()),
       "note":"Window replays are reset/cold-start and overlap in a few prior candidate clips. Archived R86 uses full-video track history and different detector; archived metrics are descriptive, not controlled cadence."}
    save(a.out/"clips-local.json",windows)
    save(a.out/"metrics.json",result)
    save(a.out/"seal.json",{"sealed_clips_sha256":sha(a.out/"clips-local.json"),
                             "sealed_metrics_sha256":sha(a.out/"metrics.json"),"historical_truth_read":False})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("native","r86","delta","out"):
        p.add_argument(k,type=Path)
    run(p.parse_args())
