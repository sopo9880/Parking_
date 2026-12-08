"""Frozen R82 detector and R81 replay, with a reusable pre-lifecycle observation stream."""
import argparse
from contextlib import ExitStack
import importlib.metadata
import json
from pathlib import Path
import platform
from time import perf_counter

import cv2 as cv
import numpy as np
import psutil
import torch
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace,YAML
from ultralytics.utils.checks import check_yaml

from audit81 import bind
from collect81 import frame_evidence
from detect82 import ARMS,CLASSES,checksum,infer,load_model,normalized,monitor_state
from frames82 import INDICES,VIEWS,geometry,native_frames,save
from full82 import appearance
from reconstruct import panel_quads

RULE=json.loads(Path(__file__).with_name("protocol.json").read_bytes())
PROFILE=RULE["detector"]


def load(path):
    return json.loads(path.read_bytes())


def stream(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def put(file,obj):
    file.write(json.dumps(obj,separators=(",",":"),allow_nan=False)+"\n")


def color_sample(panel,box):
    x,y,u,v=box
    q=panel[max(0,round(y+.24*(v-y))):round(v-.18*(v-y)),max(0,round(x+.22*(u-x))):round(u-.22*(u-x))]
    return np.median(q.reshape(-1,3),axis=0).astype(int)[::-1].tolist() if q.size else None


def observe(a):
    arm=next(x for x in ARMS if x.name=="v8m")
    if (checksum(a.weight)!=PROFILE["sha256"] or (arm.imgsz,arm.conf,arm.iou,CLASSES)!=
        (PROFILE["imgsz"],PROFILE["confidence"],PROFILE["iou"],PROFILE["classes"]) or arm.transform!="native"):
        raise RuntimeError("Frozen detector preflight disagreement")
    monitor=load(a.monitor)
    source_hash=checksum(a.video)
    known=load(a.r82/"frames/manifest.json")["source_sha256"]
    if source_hash!=known:
        raise RuntimeError("Unexpected input video")
    a.out.mkdir(parents=True,exist_ok=False)
    settings={"registered":PROFILE,"input_SHA256":source_hash,"monitor_SHA256":checksum(a.monitor),
              "weights_bytes":a.weight.stat().st_size,"python":platform.python_version(),"torch":torch.__version__,
              "CUDA":torch.version.cuda,"ultralytics":importlib.metadata.version("ultralytics"),
              "opencv":cv.__version__,"GPU":torch.cuda.get_device_name(),"tracker_yaml":check_yaml("bytetrack.yaml")}
    tracker_setup=YAML.load(settings["tracker_yaml"])
    settings.update(tracker_sha256=checksum(Path(settings["tracker_yaml"])),tracker_args=tracker_setup,
        protocol_sha256=checksum(Path(__file__).with_name("protocol.json")),batch_panels=12)
    save(a.out/"manifest.json",settings)
    bind(a.out,.55)
    from pipeline import retain_raw
    from lifecycle import Lifecycle

    torch.set_num_threads(4)
    cv.setNumThreads(4)
    model=load_model(arm,a.weight)
    grid=np.asarray(monitor["monitor_grid"]["grid_xy"])
    quads={tile:panel_quads(grid)[i] for tile,i in zip(VIEWS,INDICES,strict=True)}
    warp={tile:geometry(q)[:2] for tile,q in quads.items()}
    graphs={tile:load(a.r81/"lifecycle"/tile/"graph.json") for tile in VIEWS}
    def occlusion(tile):
        with np.load(a.r81/"lifecycle"/tile/"structure.npz") as data:
            return data["structure"].copy()
    engines={tile:Lifecycle("F_RAW",graphs[tile],occlusion(tile)) for tile in VIEWS}
    trackers={tile:BYTETracker(IterableSimpleNamespace(**tracker_setup)) for tile in VIEWS}
    recent={tile:[] for tile in VIEWS}
    serial=dict.fromkeys(VIEWS,0)
    direct_equal=dict.fromkeys(VIEWS,0)
    full_equal=dict.fromkeys(VIEWS,0)
    start=perf_counter()
    rss=0
    batch=[]
    latency=[]
    utilization=[]
    proc=psutil.Process()
    torch.cuda.reset_peak_memory_stats()
    with ExitStack() as stack:
        files={tile:stack.enter_context((a.out/f"{tile}.jsonl").open("w",encoding="utf-8")) for tile in VIEWS}
        cached={tile:iter(stream(a.r82/"full-v8m"/f"{tile}.jsonl")) for tile in VIEWS}
        def flush():
            nonlocal rss
            begin=perf_counter()
            raw=infer(model,arm,[x[2] for x in batch])
            for (t,tile,im),rows in zip(batch,raw,strict=True):
                panel=cv.resize(im,(480,270),interpolation=cv.INTER_AREA)
                direct=normalized(rows,im,"native",quads[tile])
                data=np.array([r["box"]+[r["score"],r["class"]] for r in direct],np.float32).reshape(-1,6)
                track=trackers[tile].update(Boxes(data,(270,480)),panel)
                fields=[{"class":r["class"],"box":r["box"],"contact":None,"confidence":r["score"],
                         "polygon":None,"appearance":appearance(panel,r["box"]),"rgb":color_sample(panel,r["box"])}
                        for r in direct]
                used={int(r[-1]):str(int(r[4])) for r in track if int(r[-1])<len(direct)}
                inputs=[{**fields[i],"id":track_id} for i,track_id in used.items()]
                extras,serial[tile]=retain_raw([(i,f) for i,f in enumerate(fields) if i not in used],inputs,recent[tile],serial[tile])
                recent[tile]=extras
                _,glare=frame_evidence(panel)
                linked=inputs+extras
                outcome=engines[tile].step(t,linked,glare)
                archived=next(cached[tile])
                if archived["frame"]!=t:
                    raise RuntimeError("The native timeline differs from the archive")
                direct_equal[tile]+=len(archived["direct"])==len(direct)
                full_equal[tile]+=outcome==archived["F"]
                put(files[tile],{"frame":t,"direct":direct,"input":linked,"C":outcome,"glare":glare})
            torch.cuda.synchronize()
            latency.append((perf_counter()-begin)*1000/len(batch))
            rss=max(rss,proc.memory_info().rss/2**20)
            batch.clear()
        for t,frame in enumerate(native_frames(a.video)):
            for tile in VIEWS:
                k,d=warp[tile]
                batch.append((t,tile,cv.warpPerspective(frame,k,d)))
            if len(batch)>=settings["batch_panels"]:
                flush()
            if t and t%240==0:
                elapsed=perf_counter()-start
                utilization.append(monitor_state())
                print(f"{t}/2461 | total/stage {elapsed:.0f}s | stage ETA {elapsed*(2461-t)/t:.0f}s",flush=True)
        if batch:
            flush()
    if t!=2460:
        raise RuntimeError(f"Expected 2461 frames, observed {t+1}")
    for tile,engine in engines.items():
        with (a.out/f"{tile}-transitions.jsonl").open("w",encoding="utf-8") as out:
            for event in engine.events:
                put(out,event)
    actual=model.predictor.args
    settings["effective"]={k:getattr(actual,k) for k in ("imgsz","conf","iou","classes","max_det","quantize","agnostic_nms")}
    settings["inference_fp16"]=bool(model.predictor.model.fp16)
    save(a.out/"manifest.json",settings)
    seconds=perf_counter()-start
    resources=[u for u in utilization if u is not None]
    save(a.out/"metrics.json",{"elapsed_seconds":seconds,"same_direct_count_frames":direct_equal,
         "same_lifecycle_payload_frames":full_equal,"panel_FPS":3*2461/seconds,
         "latency_ms_p50_p95_p99":np.quantile(latency,[.5,.95,.99]).tolist(),
         "allocated_MiB":torch.cuda.max_memory_allocated()/2**20,
         "reserved_MiB":torch.cuda.max_memory_reserved()/2**20,"RSS_MiB":rss,
         "system_GPU_utilization_percent_samples":[x[0] for x in resources],
         "source_kind":"native original monitor pixels; no generated image"})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("video","monitor","weight","r81","r82","out"):
        p.add_argument(key,type=Path)
    observe(p.parse_args())
