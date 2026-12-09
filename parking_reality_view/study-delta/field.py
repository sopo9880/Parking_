"""Causal full replay. The process reads the seed integer and detector streams only."""
import argparse
from collections import Counter as Hist
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

from delta import Counter, Gate, RULE, ShortTracker

CAMS=("top_left","bottom_left","bottom_right")


def read_records(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def save(path,row):
    path.write_text(json.dumps(row,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")


def run(a):
    a.out.mkdir(parents=True,exist_ok=True)
    raw=[read_records(a.r82/"full-v8m"/f"{c}.jsonl") for c in CAMS]
    event=[read_records(a.r86/"event-replay"/f"{c}.jsonl") for c in CAMS]
    evidence=RULE["boundary_evidence"]
    verified=set(evidence["verified_gate_ids"])
    gates=evidence.get("verified_gate_geometry",[])
    if {g["id"] for g in gates}!=verified:
        raise ValueError("Gate geometry and evidence identifiers must agree")
    trackers=[ShortTracker(cam,[Gate(g["id"],g["start"],g["end"]) for g in gates if g["camera"]==cam]) for cam in CAMS]
    primary=Counter(a.initial)
    corrected=Counter(a.initial)
    times=[]
    mem=[]
    episodes=[]
    reasons=Hist()
    start=perf_counter()
    with (a.out/"timeline.jsonl").open("w",encoding="utf-8") as out:
        for i,bundle in enumerate(zip(*raw,*event,strict=True)):
            m=perf_counter()
            if any(r["frame"]!=i for r in bundle[:3]) or any(r["tick"]!=i for r in bundle[3:]):
                raise ValueError("Replay sample clock mismatch")
            direct=[len(r["direct"]) for r in bundle[:3]]
            for q,r in zip(trackers,bundle[:3],strict=True):
                candidates,crossings=q.candidates(i,r["direct"])
                for crossing in crossings:
                    primary.ingest(crossing,verified)
                    corrected.ingest(crossing,verified)
                for item in candidates:
                    episodes.append(item)
                    reasons[f"{item['camera']}|{item['proposal']}|{item['edge']}"]+=1
            # No image edge or tracked disappearance has verified parking-boundary coverage.
            # Raw per-camera maximum is an independent display signal, not a same-scope count estimate.
            signal=max(direct)
            corrected.correct(i,signal,independent=True,scope_verified=False)
            counts={"A_direct_panel_sum":sum(direct),"B_R84_E_panel_sum":sum(r["counts"]["B_r84_E"] for r in bundle[3:]),
                    "C_R86_event_panel_sum":sum(r["counts"]["E_event"] for r in bundle[3:]),
                    "D_delta":primary.current,"E_gated_correction":corrected.current}
            row={"tick":i,"counts":counts,"direct_per_panel":direct,"raw_proxy":signal,
                 "entries":primary.entered,"exits":primary.left,"scope":"UNKNOWN",
                 "recent_event_count":len(episodes),"independent_correction_enabled":False}
            out.write(json.dumps(row)+"\n")
            times.append(1000*(perf_counter()-m))
            if i%300==0:
                mem.append(psutil.Process().memory_info().rss/2**20)
            if i and i%600==0:
                print(f"Replay {i}/2461 | {perf_counter()-start:.1f}s",flush=True)
    duration=perf_counter()-start
    if len(times)!=2461:
        raise ValueError("Expected full 20-minute replay")
    primary.checkpoint(a.out/"state.json")
    corrected.checkpoint(a.out/"correction-state.json")
    save(a.out/"fov-candidates.json",episodes)
    save(a.out/"runtime.json",{"ticks":len(times),"seed":a.initial,"elapsed_seconds":duration,
        "fps_replay_including_stream_reads":len(times)/duration,"cpu_counter_ms_p50_p95_p99":np.quantile(times,[.5,.95,.99]).tolist(),
        "peak_sampled_process_rss_mib":max(mem),"used_gpu":False,"detector_stage":"Full R82 GPU inference archive; no new detector inference in this run",
        "max_live_short_track_buffer":{t.cam:t.peak for t in trackers},
        "rejected_fov_proposals":len(episodes),"by_camera_direction_edge":reasons,"scope":"UNKNOWN",
        "accepted_boundary_entries":primary.entered,"accepted_boundary_exits":primary.left,"gated_corrections":0})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial",type=int)
    for name in ("r82","r86","out"):
        parser.add_argument(name,type=Path)
    run(parser.parse_args())
