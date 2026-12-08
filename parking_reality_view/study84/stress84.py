"""Run all R81 synthetic cases and replay controlled pixel-confirmed vacancy."""
import argparse
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np

from audit81 import bind
from frames82 import VIEWS,image_write,save
from observe83 import load,stream
from replay84 import Evidence,make_aided,rectangle


def simulated(stress,Lifecycle,kind,duration):
    packets,truth,links,graph,structure,focus,missing,departed=stress.make_scenario(kind,round(duration*2))
    Aided=make_aided(Lifecycle)
    standard=Lifecycle("F_RAW",graph,structure)
    experimental=Aided("F_RAW",graph,structure)
    memory=Evidence()
    board=np.full((270,480,3),80,np.uint8)
    board[116:133]=113
    for _ in range(10):
        memory.begin(board,[])
        memory.finish()
    experimental.image_evidence=memory
    outcomes={"A":[],"D":[]}
    for t,rr in enumerate(packets):
        meters=board.copy()
        data=[{k:v for k,v in r.items() if k!="truth"} for r in rr]
        for r in data:
            x,y,u,v=rectangle(r["box"])
            meters[y:v,x:u]=177
        if focus in truth[t] and all(r["truth"]!=focus for r in rr):
            # An undetected vehicle stays visually present. Add a distinct raised blocker in structural occlusion.
            if kind in ("structural_cover","park_disappear_no_evidence","rekey_parked","park_cover","long_park"):
                meters[112:136,120:159]=199
        memory.begin(meters,data)
        outcomes["A"].append(standard.step(t,data))
        outcomes["D"].append(experimental.step(t,data))
        memory.finish()
    score={m:stress.score(outcomes[m],eng.events,truth,links,focus,missing,departed)
           for m,eng in (("A",standard),("D",experimental))}
    return score,experimental.clearances


def assessment(a):
    a.output.mkdir(exist_ok=True)
    bind(a.output,.55)
    from lifecycle import Lifecycle
    import stress
    struct=a.output/"r81-regression"
    struct.mkdir(exist_ok=True)
    stress.synthetic(struct)
    audited=load(a.r82/"audit81/stress/synthetic.json")
    results=load(struct/"synthetic.json")
    score_diffs=sorted(t for t in results if results[t]!=audited.get(t))
    variants={}
    kinds=("park_cover","park_disappear_no_evidence","moving_cover","long_park","rekey_parked","structural_cover","exit",
           "exit_then_replacement","edge_exit","edge_exit_then_replacement","parked_departure_unobserved","crossing","multi")
    for name in kinds:
        ds=(15,30) if name=="long_park" else stress.DURATIONS if name in ("park_cover","moving_cover") else (2,8)
        for d in ds:
            x,cleared=simulated(stress,Lifecycle,name,d)
            variants[f"{name}_{d:g}s"]={"scores":x,"D_clearances":cleared}
    save(a.output/"synthetic.json",{"cases":len(results),"prior_audited_score_differences":score_diffs,"appearance_enabled":variants})
    dates=load(a.root/"replay/metrics.json")
    for tile in VIEWS:
        differences=dates["views"][tile]["R83_vs_R82_case_times"]
        sorted_cases=sorted(differences,key=lambda z:-z["absolute_error_delta"])[:4]
        cap=cv.VideoCapture(str(a.r83/"reality-view"/tile/"cctv.mp4"))
        rows={r["frame"]:r for r in stream(a.root/"replay"/tile/"operational.jsonl") if r["frame"] in {v["frame"] for v in sorted_cases}}
        matrix=[]
        for k,case in enumerate(sorted_cases):
            t=case["frame"]
            cap.set(cv.CAP_PROP_POS_FRAMES,t)
            ok,frame=cap.read()
            if not ok:
                raise IOError("Could not read flagged case frame")
            for mode,color in (("A",(212,187,82)),("D",(117,201,245))):
                for v in rows[t]["modes"][mode]["estimated"]:
                    x,y,u,z=rectangle(v["box"])
                    cv.rectangle(frame,(x,y),(u,z),color,1)
                    cv.putText(frame,f"{mode} #{v['id']}",(x,max(12,y)),cv.FONT_HERSHEY_SIMPLEX,.31,color,1,cv.LINE_AA)
            l=cv.copyMakeBorder(frame,0,30,0,0,cv.BORDER_CONSTANT,value=(22,23,27))
            cv.putText(l,f"{t/2:.1f}s | Ref {case['truth']} | R82 {case['R82']} | R83 {case['R83_fixed']}",
                       (8,288),cv.FONT_HERSHEY_SIMPLEX,.43,(241,228,218),1,cv.LINE_AA)
            matrix.append(l)
        cap.release()
        if matrix:
            image_write(a.output/f"{tile}-count-cases.png",np.vstack(matrix))
    save(a.output/"limits.json",{"actual_exit_and_ID_truth":None,"field_pixel_vacancy_precision":None,
        "review_scope":"CCTV locally annotated by software for historical aggregate differences; no human vehicle box truth."})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","r82","r83","output"):
        p.add_argument(k,type=Path)
    assessment(p.parse_args())
