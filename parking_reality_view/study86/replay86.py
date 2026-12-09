"""Replay A-F under fixed clocks and evaluate aggregate observations after inference."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import psutil

from event86 import Presence, RULE, T, occupied_states
from frames82 import VIEWS, save
from observe83 import load, put, stream
from score85 import errors


def graph_at(path):
    for file in sorted(path.glob("map-*.json")):
        data=load(file)
        proposals=[]
        for e in data["elements"]:
            if e["type"]!="PARK" or e["state"] not in ("SUPPORTED","STABLE"):
                continue
            points=e["geometry"]
            if len(points)!=4 or not all(isinstance(x,(int,float)) for x in points):
                continue
            proposals.append({"space_id":e["id"],"center":e["center"],"first":e["first"],
                "distinct_evidence_events":e["distinct_evidence_events"],"box_width":points[2]-points[0],"vehicle_bbox_proxy":points})
        yield data["tick"],proposals


def run_one(a,cam,history):
    earned=Presence()
    graph_iter=iter(graph_at(a.r84/"replay"/cam))
    graph_time,graph=0,[]
    pending=next(graph_iter,None)
    previous={}
    limitless={}
    last_seen={}
    camera=cv.VideoCapture(str(a.r83/"reality-view"/cam/"cctv.mp4"))
    work=a.out/f"{cam}.jsonl"
    sample=defaultdict(list)
    candidate_ticks=Counter()
    by_state=Counter()
    gb=[]
    rss=[]
    phase=perf_counter()
    with work.open("w",encoding="utf-8") as output:
        for source in stream(a.r83/"observations"/f"{cam}.jsonl"):
            t=source["frame"]
            while pending and pending[0]<=t:
                graph_time,graph=pending
                pending=next(graph_iter,None)
            start=perf_counter()
            okay,image=camera.read()
            if not okay:
                raise RuntimeError(f"Monitor replay ended before tick {t}")
            rows=source["C"]["observed"]
            base=source["C"]
            active={row["id"]:row for row in rows}
            last_seen.update({k:t for k in active})
            limitless.update(active)
            for value in base["exit_candidates"]:
                limitless.pop(value["id"],None)
            states=earned.step(t,rows,image)
            occupancy=occupied_states(graph,states,previous,earned.evidence,t)
            previous=occupancy
            x=len(rows)
            ds=sum(t-last<=T["fixed_memory_ticks"] and k not in active for k,last in last_seen.items())
            selected=sum(any(np.linalg.norm(np.subtract(row["contact"],q["center"]))/max(18,q["box_width"])<.65
                  for q in graph) for row in states["estimated"] if row["motion"]=="PARKED")
            trial={"A_direct":len(source["direct"]),"B_r84_E":x+len(base["estimated"]),
                "C_indefinite_control":len(limitless),"D_fixed_8s":x+ds,"E_event":x+len(states["estimated"]),
                "F_event_graph":x+selected}
            candidate_ticks.update(v["state"] for v in occupancy.values())
            by_state.update(v["presence"] for name in states for v in states[name])
            put(output,{"tick":t,"counts":trial,"events":states,"occupancy":occupancy,"map_tick":graph_time})
            if t in history:
                sample["ticks"].append(t)
                sample["truth"].append(history[t])
                for k,v in trial.items():
                    sample[k].append(v)
                sample["E_confirmed_only"].append(x)
            gb.append((perf_counter()-start)*1000)
            if t%300==0:
                rss.append(psutil.Process().memory_info().rss/2**20)
    camera.release()
    save(a.out/f"{cam}-journal.json",{"events":earned.events,"appearance_candidates":earned.quality,
                                    "checkpoint":earned.snapshot(t)})
    return {"ticks":t+1,"held":len(sample["ticks"]),"count":{k:errors(sample["truth"],v) for k,v in sample.items() if k not in ("ticks","truth")},
            "presence_state_rows":by_state,"occupancy_candidate_tile_ticks":candidate_ticks,"event_counts":Counter(v["event"] for v in earned.events),
            "latency_ms_p50_p95_p99":np.quantile(gb,[.5,.95,.99]).tolist(),
            "rss_peak_mib_sampled":max(rss),"elapsed_s":perf_counter()-phase,
            "first_tick_known_tracks_loaded":0,"last_supported_candidate_count":len(graph)}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("r81","r83","r84","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    history=load(a.r81/"historical"/"historical-points.json")
    scores={}
    for cam in VIEWS:
        scores[cam]=run_one(a,cam,{v["tick"]:v["truth"] for v in history[cam]["historical"]})
        print(f"{cam} {scores[cam]['ticks']} ticks | {scores[cam]['elapsed_s']:.1f}s",flush=True)
    save(a.out/"metrics.json",scores)
