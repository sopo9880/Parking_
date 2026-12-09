"""Full native decode and controlled inference replay with the real current-tick batch."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import psutil
import torch

from detect82 import ARMS, load_model, monitor_state, normalized
from frames82 import INDICES, VIEWS, geometry, native_frames, panel_quads, save
from observe83 import checksum, load, put, stream

RULE=load(Path(__file__).with_name("protocol.json"))["batch"]


def run(a):
    if checksum(a.weight)!=RULE["weight_sha256"]:
        raise ValueError("Unexpected detector weights")
    a.out.mkdir(parents=True,exist_ok=True)
    quads=[panel_quads(np.asarray(load(a.monitor)["monitor_grid"]["grid_xy"]))[i] for i in INDICES]
    rect=[geometry(q)[:2] for q in quads]
    arm=next(x for x in ARMS if x.name=="v8m")
    for size,precision in a.configs:
        name=f"fp{precision}_b{size}"
        baseline=[iter(stream(a.r82/"full-v8m"/f"{k}.jsonl")) for k in VIEWS]
        model=load_model(arm,a.weight)
        lat=[]
        wall=[]
        counts=np.zeros((3,4),np.int64)
        baseline_total=np.zeros(3,np.int64)
        sampled=[]
        tick=0
        sequence=[]
        start=perf_counter()
        step=start
        torch.cuda.reset_peak_memory_stats()

        def infer(images,writer):
            nonlocal tick,step
            begin=perf_counter()
            result=model.predict(images,imgsz=960,device="cuda",quantize=precision,classes=RULE["classes"],
                conf=.25,iou=.60,agnostic_nms=False,max_det=150,verbose=False)
            torch.cuda.synchronize()
            if bool(model.predictor.model.fp16)!=(precision==16):
                raise RuntimeError("Precision mismatch")
            if len(result)!=len(images):
                raise RuntimeError("Prediction entry count mismatch")
            lat.append((perf_counter()-begin)*1000)
            for j in range(0,len(result),3):
                deck=[]
                for i,pred in enumerate(result[j:j+3]):
                    raw=pred.boxes.data.detach().cpu().float().numpy()
                    objects=[{"box":r[:4].tolist(),"score":float(r[4]),"class":int(r[5]),"evidence":"full"} for r in raw]
                    result_boxes=normalized(objects,images[j+i],"native",quads[i])
                    old=next(baseline[i])
                    if old["frame"]!=tick:
                        raise RuntimeError("R82 tick mismatch")
                    old_n=len(old["direct"])
                    new_n=len(result_boxes)
                    baseline_total[i]+=old_n
                    counts[i]+=[new_n,new_n!=old_n,new_n>old_n,new_n<old_n]
                    deck.append(new_n)
                put(writer,{"tick":tick,"counts":deck})
                tick+=1
            now=perf_counter()
            wall.append((now-step)*1000)
            step=now
            if (tick-1)//600!=(tick-1-len(result)//3)//600:
                sampled.append([*monitor_state(),psutil.Process().memory_info().rss/2**20])
                print(f"{name} {tick} ticks | {now-start:.0f}s",flush=True)
        with (a.out/f"{name}.jsonl").open("w",encoding="utf-8") as output:
            for frame in native_frames(a.video):
                sequence.extend(cv.warpPerspective(frame,M,d) for M,d in rect)
                if len(sequence)==size:
                    infer(sequence,output)
                    sequence=[]
            if sequence:
                infer(sequence,output)
        elapsed=perf_counter()-start
        save(a.out/f"{name}.json",{"ticks":tick,"scope":"full native 2 Hz; causal same tick batch3 vs up to 1.5s future wait batch12",
            "settings":RULE,"actual_batch":size,"actual_fp16":bool(model.predictor.model.fp16),
            "elapsed_seconds":elapsed,"effective_replay_ticks_per_s":tick/elapsed,
            "predict_batch_ms_p50_p95_p99":np.quantile(lat,[.50,.95,.99]).tolist(),
            "decode_warp_and_predict_batch_ms_p50_p95_p99":np.quantile(wall,[.50,.95,.99]).tolist(),
            "cuda_peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20,
            "resources_sampled_gpu_percent_vram_mib_rss_mib":sampled,
            "baseline_total":baseline_total.tolist(),"per_camera":[dict(zip(("total","mismatch_ticks","increase","decrease"),map(int,x))) for x in counts]})
        del model
        torch.cuda.empty_cache()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("video","monitor","weight","r82","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--configs",default="3:16,12:16,3:32,12:32")
    a=p.parse_args()
    a.configs=[tuple(map(int,x.split(":"))) for x in a.configs.split(",")]
    run(a)
