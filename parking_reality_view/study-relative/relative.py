"""Causal count-only estimators and label-free motion inspection."""
import argparse
from collections import Counter,deque
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import psutil

from field import CAMS, read_records, save

RULE=json.loads(Path(__file__).with_name("protocol.json").read_bytes())
MODES=("A_fixed","B_boundary","C_direct","D_trailing","E_motion","F_overlap","G_hybrid")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


class Relative:
    def __init__(self,seed,anchor):
        if type(seed) is not int or seed<0:
            raise ValueError("Seed must be a nonnegative integer")
        self.seed=seed
        self.anchor=np.array(anchor,dtype=int)
        self.stack=deque(maxlen=RULE["causal_window_ticks"])
        self.active=deque(maxlen=RULE["recent_motion_ticks"])
        self.candidate=self.anchor.copy()
        self.accepted=self.anchor.copy()
        self.change=np.full(3,-1000,dtype=int)
        self.streak=np.zeros(3,dtype=int)
        self.last_gate=0
        self.gate_rebase=(0,0)
        self.gate_hold_until=-1

    def step(self,t,counts,motion,boundary_net):
        now=np.asarray(counts,dtype=int)
        self.stack.append(now)
        self.active.append(np.asarray(motion,dtype=bool))
        # A causal lower median avoids hand-picked ties in the startup window.
        trail=np.sort(np.stack(self.stack),axis=0)[(len(self.stack)-1)//2]
        stable=trail==self.candidate
        self.streak=np.where(stable,self.streak+1,1)
        self.candidate=trail
        enough=self.streak>=RULE["sustained_ticks"]
        trace=np.any(self.active,axis=0)
        updated=enough & trace & (self.accepted!=self.candidate)
        self.accepted=np.where(updated,self.candidate,self.accepted)
        self.change=np.where(updated,t,self.change)
        raw=int(np.sum(now-self.anchor))
        median=int(np.sum(trail-self.anchor))
        vector=self.accepted-self.anchor
        gated=int(np.sum(vector))
        overlap=0
        uncertain=False
        for sign in (-1,1):
            members=np.where(vector*sign>0)[0]
            for i,index in enumerate(members):
                if len(members[i:])<2:
                    break
                cohort=[j for j in members[i:] if abs(self.change[j]-self.change[index])<=RULE["duplicate_window_ticks"]]
                if len(cohort)>=2:
                    # A conservative hypothesis. Distinct simultaneous vehicles can be suppressed.
                    same=[abs(int(vector[j])) for j in cohort]
                    overlap+=sign*(sum(same)-max(same))
                    uncertain=True
                    break
        combined=gated-overlap
        if boundary_net!=self.last_gate:
            self.gate_hold_until=t+RULE["causal_window_ticks"]+RULE["sustained_ticks"]+RULE["duplicate_window_ticks"]
            self.last_gate=boundary_net
        if t<=self.gate_hold_until:
            self.gate_rebase=(combined,boundary_net)
        before,gate=self.gate_rebase
        hybrid=combined-before+gate
        result=(self.seed,self.seed+boundary_net,self.seed+raw,self.seed+median,self.seed+gated,self.seed+combined,self.seed+hybrid)
        return dict(zip(MODES,result,strict=True)),{"overlap_ambiguous":uncertain,"overlap_adjustment":overlap,
               "motion_updates":np.where(updated)[0].tolist(),"trail_per_camera":trail.tolist()}


class Visual:
    def __init__(self):
        self.previous=None
        self.brightness=None

    def update(self,frame):
        small=cv.resize(frame,(240,135),interpolation=cv.INTER_AREA)[8:-8,8:-8]
        gray=cv.cvtColor(small,cv.COLOR_BGR2GRAY).astype(np.int16)
        white=(np.max(small,axis=2)-np.min(small,axis=2)<=34)&(gray>=224)
        if self.previous is None:
            fraction,shift,bright_change,repeat=0.,0.,0.,False
        else:
            delta=gray-self.previous
            shift=float(np.median(delta))
            fraction=float(np.mean(np.abs(delta-shift)>=RULE["min_luma_difference"]))
            bright_change=float(np.mean(white!=self.brightness))
            repeat=float(np.mean(np.abs(delta-shift)))<.40
        self.previous=gray
        self.brightness=white
        active=fraction>=RULE["min_active_pixel_fraction"] and abs(shift)<=RULE["max_signed_luma_shift"] and bright_change<=RULE["max_neutral_bright_change"]
        return {"active":active,"change_fraction":fraction,"global_luma_shift":shift,
                "bright_mask_change":bright_change,"near_repeat_proxy":repeat}


def run(a):
    cv.setNumThreads(2)
    a.out.mkdir(parents=True,exist_ok=True)
    caps=[cv.VideoCapture(str(a.r83/"reality-view"/c/"cctv.mp4")) for c in CAMS]
    raw=[read_records(a.r82/"full-v8m"/f"{c}.jsonl") for c in CAMS]
    old=read_records(a.delta_root/"field"/"timeline.jsonl")
    optics=[Visual() for _ in CAMS]
    timings=[]
    rss=[]
    record=[]
    run=None
    audit=Counter()
    t0=perf_counter()
    try:
        with (a.out/"timeline.jsonl").open("w",encoding="utf-8") as f:
            for t,batch in enumerate(zip(*raw,old,strict=True)):
                previous=batch[3]
                if t!=previous["tick"] or any(t!=r["frame"] for r in batch[:3]):
                    raise ValueError("Input display clock mismatch")
                start=perf_counter()
                quality=[]
                vals=[]
                for i,cap in enumerate(caps):
                    ok,video=cap.read()
                    if not ok:
                        raise OSError(f"Panel video ended at {t}")
                    signal=optics[i].update(video)
                    boxes=batch[i]["direct"]
                    signal["weak_count"]=sum(.25<=x["score"]<.30 for x in boxes)
                    audit[f"{CAMS[i]}_active"]+=signal["active"]
                    audit[f"{CAMS[i]}_near_repeat_proxy"]+=signal["near_repeat_proxy"]
                    audit[f"{CAMS[i]}_large_luma_or_bright_mask_change"]+=(
                       abs(signal["global_luma_shift"])>RULE["max_signed_luma_shift"] or signal["bright_mask_change"]>RULE["max_neutral_bright_change"])
                    vals.append(len(boxes))
                    quality.append(signal)
                if run is None:
                    run=Relative(a.seed,vals)
                result,meta=run.step(t,vals,[v["active"] for v in quality],previous["entries"]-previous["exits"])
                f.write(json.dumps({"tick":t,"count":result,"raw":vals,"image_proxies":quality,**meta})+"\n")
                if record:
                    shift=sum(abs(q-v) for q,v in zip(vals,record[-1][1]))
                else:
                    shift=0
                record.append((t,vals,shift,sum(v["change_fraction"] for v in quality)))
                timings.append((perf_counter()-start)*1000)
                if t%300==0:
                    rss.append(psutil.Process().memory_info().rss/2**20)
    finally:
        for cap in caps:
            cap.release()
    elapsed=perf_counter()-t0
    if len(record)!=2461:
        raise ValueError("Incomplete field replay")
    probe=RULE["fast_probe"]
    selected=[]
    for t,_,change,activity in sorted(record[10:-18],key=lambda q:(q[2],q[3],-q[0]),reverse=True):
        start=max(0,t//2-2)
        if all(abs(start-x)>=probe["minimum_spacing_seconds"] for x in selected):
            selected.append(start)
        if len(selected)==probe["windows"]:
            break
    save(a.out/"probe-windows.json",sorted(selected))
    save(a.out/"run.json",{"frames":len(record),"anchor":run.anchor.tolist(),"seed":a.seed,"scope":"Physical boundary and sensor synchronization unverified",
        "elapsed_s":elapsed,"analysis_fps":len(record)/elapsed,"ms_p50_p95_p99":np.quantile(timings,[.5,.95,.99]).tolist(),
        "sampled_max_rss_mib":max(rss),"gpu_new_model_runs_in_this_stage":False,"frame_change_proxies":audit,
        "sealed_timeline_sha256":sha(a.out/"timeline.jsonl"),"probe_schedule_sha256":sha(a.out/"probe-windows.json")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed",type=int)
    for k in ("r82","r83","delta_root","out"):
        p.add_argument(k,type=Path)
    run(p.parse_args())
