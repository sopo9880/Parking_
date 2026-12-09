"""Known vehicle-instance truth for event/lifecycle and independent candidate occupancy."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np

from event86 import Presence, occupied_states
from frames82 import save


CASES=("missing_30min","missed_departure","missed_arrival","occluded_departure",
    "replacement_equal_count","similar_replacement_same_space","departure_and_bay_occluded",
    "simultaneous_motion","process_restart","bad_initial_count","cumulative_event_errors","boundary_roundtrip")


def obj(key,x=154,motion="PARKED",velocity=0):
    return {"id":key,"box":[x,100,x+32,125],"contact":[x+16,125],"velocity_px_s":[velocity,0],
            "confidence":.91,"class":2,"motion":motion}


def packet(case,t):
    a=obj("A")
    truth={}
    drawn=[]
    seen=[]
    recorded=[]
    if t<12:
        if case=="bad_initial_count" and t==4:
            seen=[obj("spurious")]
        return truth,drawn,seen,recorded
    if case=="missing_30min":
        truth={"A":a};drawn=[a];seen=[a] if t<26 or t>=3640 else []
    elif case=="missed_arrival":
        truth={"A":a};drawn=[a];seen=[a] if t>=24 else []
    elif case in ("replacement_equal_count","similar_replacement_same_space"):
        b=obj("B",154 if case.endswith("same_space") else 210)
        truth={"A":a} if t<32 else {"B":b}
        drawn=list(truth.values());seen=drawn
        if case.endswith("same_space") and 32<=t<38:
            seen=[a]  # realistic upstream Local-ID swap, unchanged count.
    elif case in ("simultaneous_motion","boundary_roundtrip","cumulative_event_errors"):
        k=t-12
        # Camera-edge crossings, with a second vehicle's independent trajectory.
        if k%28<23:
            va=obj(f"A{k//28}",min(447,k%28*20),"MOVING",40)
            truth[va["id"]]=va
            drawn.append(va)
            if case!="cumulative_event_errors" or k%28 not in (0,1,21,22):
                seen.append(va)
            if k%28==0:
                recorded.append(("entry",va["id"]))
        elif k%28==23:
            recorded.append(("exit",f"A{k//28}"))
        if case=="simultaneous_motion" and 1<=k<=18:
            b=obj("B",max(0,445-k*14),"MOVING",-28)
            b["box"]=[b["box"][0],139,b["box"][2],171]
            b["contact"][1]=171
            truth["B"]=b;drawn.append(b);seen.append(b)
    else:
        cutoff=32
        if case in ("bad_initial_count","process_restart") or t<cutoff:
            truth={"A":a};drawn=[a]
            if case!="process_restart" or t<26 or t>=40:
                seen=[a]
        if case in ("occluded_departure","departure_and_bay_occluded") and 29<=t<49:
            blocker=obj("blocker",157,"MOVING",18)
            drawn.append(blocker);seen=[blocker];truth["blocker"]=blocker
            if case.endswith("bay_occluded"):
                seen=[]  # Visible pixels still change; no independent blocker detection.
    return truth,drawn,seen,recorded


def compare(case):
    engine=Presence()
    forever=set()
    fixed={}
    prior={}
    counts=defaultdict(Counter)
    ghosts=defaultdict(lambda:defaultdict(int))
    longest=defaultdict(int)
    event_truth=[]
    outputs=[]
    restored_unknown=None
    ending=3652 if case=="missing_30min" else 156 if case=="cumulative_event_errors" else 72
    for t in range(ending):
        true,drawn,seen,recorded=packet(case,t)
        frame=np.full((270,480,3),78,np.uint8)
        frame[116:130]=108
        for row in drawn:
            a,b,c,d=row["box"]
            frame[b:d,a:c]=174 if row["id"]!="blocker" else 110
        if case=="process_restart" and t==29:
            prior=engine.snapshot(t-1)
            restored_unknown=all(q["state"]=="UNKNOWN" for q in prior["known"])
            engine=Presence()
            forever.clear()
            fixed.clear()
        states=engine.step(t,seen,frame)
        now={v["id"] for v in seen}
        forever.update(now)
        fixed.update({k:t for k in now})
        estimates={v["id"] for v in states["estimated"]}
        for v in states["exit_candidates"]:
            # The blind controls receive no pixel evidence. Only explicit camera exit truth is absent here.
            assert v["id"] not in now
        for mode,pred in {"direct":now,"indefinite":forever.copy(),"fixed_8s":{k for k,z in fixed.items() if t-z<=16},
                          "event":now|estimates}.items():
            c=counts[mode]
            c["absolute_count_error"]+=abs(len(pred)-len(true))
            c["extra_vehicle_ticks"]+=len(pred-true.keys())
            c["missed_vehicle_ticks"]+=len(true.keys()-pred)
            c["correct_vehicle_ticks"]+=len(true.keys()&pred)
            c["same_count_wrong_instances"]+=len(pred)==len(true) and pred!=set(true)
            for key in list(ghosts[mode]):
                if key not in (pred-true.keys()):
                    del ghosts[mode][key]
            for key in pred-true.keys():
                ghosts[mode][key]+=1
                longest[mode]=max(longest[mode],ghosts[mode][key])
        event_truth.extend((t,k,i) for k,i in recorded)
        outputs.append((len(states["unknown"]),len(now)))
    event_map={"FOV_ENTRY_CANDIDATE":"entry","FOV_EXIT_CANDIDATE":"exit"}
    considered=[(r["tick"],event_map[r["event"]],r["id"]) for r in engine.events if r["event"] in event_map]
    matched=set()
    for t,label,key in considered:
        for z,record in enumerate(event_truth):
            if z not in matched and record[1:]==(label,key) and abs(t-record[0])<=3:
                matched.add(z)
                break
    return {"ticks":ending,"counts":{mode:dict(v)|{"mae":v["absolute_count_error"]/ending,
                "longest_extra_run_s":longest[mode]/2} for mode,v in counts.items()},
            "candidate_entry_exit":{"predicted":len(considered),"eligible_truth":len(event_truth),"matched":len(matched),
                "precision":len(matched)/len(considered) if considered and event_truth else None,
                "recall":len(matched)/len(event_truth) if event_truth else None},
            "unknown_object_ticks":sum(x[0] for x in outputs),"confirmed_detection_ticks":sum(x[1] for x in outputs),
            "restart_prior_never_confirms":restored_unknown,
            "events":Counter(r["event"] for r in engine.events)}


if __name__=="__main__":
    cv.setNumThreads(2)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    a=p.parse_args()
    results={}
    for k in CASES:
        results[k]=compare(k)
        print(k,flush=True)
    save(a.dest,results)
