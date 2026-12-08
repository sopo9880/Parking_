"""Replay one frozen native-image detector across the original video with unchanged R81 lifecycle."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import psutil
import torch
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace
from ultralytics.utils.checks import check_yaml
from ultralytics.utils import YAML

from audit81 import bind
from collect81 import frame_evidence
from detect82 import ARMS, checkpoint, checksum, infer, load_model, normalized, percentile
from frames82 import INDICES,VIEWS,geometry,native_frames,save
from reconstruct import panel_quads


def appearance(im,box):
    a,b,c,d=np.rint(box).astype(int)
    crop=im[b:d,a:c]
    if not crop.size:
        return None
    hsv=cv.cvtColor(crop,cv.COLOR_BGR2HSV)
    hist=cv.calcHist([hsv],[0,1],None,[8,3],[0,180,0,256]).reshape(-1)
    return (hist/max(hist.sum(),1)).tolist()


def main(a):
    cv.setNumThreads(4)
    torch.set_num_threads(4)
    a.output.mkdir(parents=True,exist_ok=False)
    bind(a.output,.55)
    from pipeline import retain_raw
    from lifecycle import Lifecycle
    arm=next(x for x in ARMS if x.name==a.arm and x.transform=="native" and not x.tiles)
    weight=checkpoint(a,arm.model)
    model=load_model(arm,weight)
    H={}
    quad={}
    grid=np.asarray(json.loads(a.monitor.read_bytes())["monitor_grid"]["grid_xy"])
    for name,idx in zip(VIEWS,INDICES,strict=True):
        quad[name]=panel_quads(grid)[idx]
        H[name]=geometry(quad[name])[:2]
    graph={tile:json.loads((a.r81/"lifecycle"/tile/"graph.json").read_bytes()) for tile in VIEWS}
    structure={}
    for tile in VIEWS:
        with np.load(a.r81/"lifecycle"/tile/"structure.npz") as data:
            structure[tile]=data["structure"].copy()
    tracker_args=IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml")))
    engines={tile:Lifecycle("F_RAW",graph[tile],structure[tile]) for tile in VIEWS}
    trackers={tile:BYTETracker(tracker_args) for tile in VIEWS}
    seeds={tile:[] for tile in VIEWS}
    serial={tile:0 for tile in VIEWS}
    start=perf_counter()
    elapsed=[]
    gpu_s=0
    count=0
    rss=0
    proc=psutil.Process()
    torch.cuda.reset_peak_memory_stats()
    with ExitStack() as stack:
        files={tile:stack.enter_context((a.output/f"{tile}.jsonl").open("w",encoding="utf-8")) for tile in VIEWS}
        batch=[]
        def flush():
            nonlocal count,gpu_s,rss
            stage=perf_counter()
            outputs=infer(model,arm,[im for _,_,im in batch])
            gpu_s+=perf_counter()-stage
            for (t,tile,native),rows in zip(batch,outputs,strict=True):
                panel=cv.resize(native,(480,270),interpolation=cv.INTER_AREA)
                observations=normalized(rows,native,"native",quad[tile])
                data=np.array([d["box"]+[d["score"],d["class"]] for d in observations],dtype=np.float32).reshape(-1,6)
                result=trackers[tile].update(Boxes(data,(270,480)),panel)
                inputs=[]
                used=set()
                for tr in result:
                    index=int(tr[-1])
                    if index>=len(observations):
                        continue
                    d=observations[index]
                    used.add(index)
                    inputs.append({"id":str(int(tr[4])),"class":d["class"],"box":d["box"],"contact":None,
                                   "confidence":d["score"],"appearance":appearance(panel,d["box"]),"polygon":None})
                raw=[]
                for i,d in enumerate(observations):
                    if i not in used:
                        raw.append((i,{"class":d["class"],"box":d["box"],"contact":None,"confidence":d["score"],
                                       "appearance":appearance(panel,d["box"]),"polygon":None}))
                extra,serial[tile]=retain_raw(raw,inputs,seeds[tile],serial[tile])
                seeds[tile]=extra
                _,glare=frame_evidence(panel)
                state=engines[tile].step(t,inputs+extra,glare)
                payload={"frame":t,"F":state,"direct":observations}
                files[tile].write(json.dumps(payload,separators=(",",":"))+"\n")
            count+=len(batch)//3
            rss=max(rss,proc.memory_info().rss/2**20)
            elapsed.append((perf_counter()-stage)*1000/len(batch))
            batch.clear()
        for t,frame in enumerate(native_frames(a.video)):
            for tile in VIEWS:
                transform,dims=H[tile]
                batch.append((t,tile,cv.warpPerspective(frame,transform,dims)))
            if len(batch)>=12:
                flush()
            if t and t%240==0:
                sec=perf_counter()-start
                eta=(2460-t)*sec/t
                print(f"Integration {t}/2461 | total/stage {sec:.0f}s | stage/overall ETA {eta:.0f}s",flush=True)
        if batch:
            flush()
    if count!=2461:
        raise RuntimeError(f"Expected 2461 sample frames, got {count}")
    for tile,engine in engines.items():
        with (a.output/f"{tile}-transitions.jsonl").open("w",encoding="utf-8") as out:
            for record in engine.events:
                out.write(json.dumps(record)+"\n")
    save(a.output/"metrics.json",{"arm":a.arm,"weights_sha256":checksum(weight),"frames_per_camera":count,
         "physical":"frozen","ground_contact":"box bottom proxy","elapsed_seconds":perf_counter()-start,
         "per_panel_batch_amortized_inference_and_lifecycle_ms_p50_p95_p99":percentile(elapsed),
         "detector_total_seconds":gpu_s,"peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20,
         "peak_reserved_MiB":torch.cuda.max_memory_reserved()/2**20,"sampled_RSS_MiB":rss})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("video","monitor","weights","legacy","r81","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--arm",default="v26m")
    main(p.parse_args())
