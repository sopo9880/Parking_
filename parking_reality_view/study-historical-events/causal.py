"""Six actual frozen-engine passes over common detector frames, without labels."""
import argparse
from collections import Counter as Histogram
from concurrent.futures import ProcessPoolExecutor
import json
import mmap
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from capture import RULE,save,sha
from delta import Counter
from events import ShortEvidence

CAMS=("top_left","bottom_left","bottom_right")
ANCHOR=RULE["ticks_10hz_inclusive"]-1


def offsets(path):
    index=[]
    with path.open("rb") as f:
        while True:
            at=f.tell()
            if not f.readline():
                break
            index.append(at)
        index.append(f.tell())
    if len(index)!=ANCHOR+2:
        raise ValueError("Unexpected detector timeline length")
    return index


def trial(root,hz,mode,positions,seed):
    cv.setNumThreads(1)
    stride=10//hz
    grays=np.load(root/"grays.npy",mmap_mode="r")
    if grays.shape!=(ANCHOR+1,3,135,240):
        raise ValueError("Unexpected image staging dimensions")
    begin=perf_counter()
    labels=[]
    total_steps=0
    states=Histogram()
    emitted=Histogram()
    with (root/"detect.jsonl").open("rb") as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as raw:
        def observation(t):
            q=json.loads(raw[positions[t]:positions[t+1]])
            if q["tick"]!=t:
                raise ValueError("Detection clock mismatch")
            return q
        for end in range(100,ANCHOR+1,100):
            score_start=end-100
            feed_start=max(0,end-120 if mode=="cold" else score_start-300)
            # Every requested boundary is aligned to all three sampling cadences.
            if feed_start%stride or end%stride:
                raise ValueError("Sampling schedule is off phase")
            cnt=Counter(seed)
            tracks=[ShortEvidence(k,counter=cnt,episode_prefix=f"{mode}:{hz}:{end}") for k in CAMS]
            episode=[]
            prior_seed=seed
            score_state=Histogram()
            at=None
            for t in range(feed_start,end+1,stride):
                q=observation(t)
                for j,engine in enumerate(tracks):
                    now=engine.step(t/10,q["observations"][j],grays[t,j],q["obscured"][j])
                    total_steps+=1
                    if t>score_start:
                        score_state.update(now)
                if t==score_start:
                    prior_seed=cnt.current
                if t==end:
                    at=q
            for camera,engine in zip(CAMS,tracks,strict=True):
                batch=[r for r in engine.history if score_start/10<r["time"]<=end/10]
                how=Histogram(r["state"] for r in batch)
                parking=how.get("PARKED",0)
                arrivals=sum(r["state"]=="PARKED" and r["details"].get("observed_arrival",False) for r in batch)
                episode.append({"camera":camera,"emitted":how,"observed_park_arrivals":arrivals,
                    "local_parking_change_proxy":arrivals-how.get("POSITION_LEFT",0),
                    "parked_state_transitions":parking})
                emitted.update(how)
            if cnt.current!=seed or cnt.entered or cnt.left:
                raise ValueError("No physical boundary was provided to this replay")
            states.update(score_state)
            labels.append({"end_tick_10hz":end,"cold_or_warm":mode,"count":cnt.current,"physical_delta":cnt.current-prior_seed,
                "direct_per_camera":[len(x) for x in at["observations"]],"scope_entry":cnt.entered,"scope_exit":cnt.left,
                "score_first_tick_excluded":score_start,"feed_first_tick":feed_start,
                "full_30s_warm":mode=="warm" and score_start-feed_start==300,"local_event_diagnostics":episode})
            if end%3000==0:
                print(f"Frozen engine {hz}Hz {mode}: {end//100}/123 | {perf_counter()-begin:.0f}s",flush=True)
    return {"hz":hz,"initialization":mode,"score_windows":len(labels),"camera_steps_including_preroll":total_steps,
            "elapsed_s":perf_counter()-begin,"diagnostic_emits":emitted,"sampled_states":states,
            "full_warm_scoring_windows":sum(x["full_30s_warm"] for x in labels),"windows":labels}


def run(a):
    detector=json.loads((a.native/"metrics.json").read_bytes())
    if sha(a.native/"detect.jsonl")!=detector["sealed_detection_sha256"]:
        raise ValueError("Shared detector stream was changed")
    ix=offsets(a.native/"detect.jsonl")
    a.out.mkdir(parents=True,exist_ok=True)
    modes=[(hz,arm) for hz in RULE["cadences"] for arm in ("cold","warm")]
    with ProcessPoolExecutor(max_workers=6) as workers:
        job={protocol:workers.submit(trial,a.native,*protocol,ix,a.seed) for protocol in modes}
        for (hz,mode),task in job.items():
            result=task.result()
            save(a.out/f"{hz}Hz-{mode}.json",result)
            print(f"{hz}Hz {mode} complete | {result['camera_steps_including_preroll']} camera samples | {result['elapsed_s']:.1f}s",flush=True)
    save(a.out/"seal.json",{"detector_sha256":detector["sealed_detection_sha256"],
         "trials_sha256":{f.name:sha(f) for f in sorted(a.out.glob("*Hz-*.json"))},
         "cases":123,"seed":a.seed,"historical_answer_file_read":False})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed",type=int)
    for name in ("native","out"):
        parser.add_argument(name,type=Path)
    run(parser.parse_args())
