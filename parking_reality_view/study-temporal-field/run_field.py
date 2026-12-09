"""Run the Hyundai cache without importing historical counts or previous tracking IDs."""
import argparse
from collections import Counter
from functools import partial
from hashlib import file_digest,sha256
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import cv2 as cv
import numpy as np
import psutil

from core import frame_features,make_edges,fit,indexed,trajectories,flow,iou

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"study-aisle-count"))
from replay import classify
from zones import probe

CAMS=("top_left","bottom_left","bottom_right")
MODES=("immediate","window","temporal","offline")


def read(path):
    return json.loads(path.read_bytes())


def save(path,payload):
    temp=path.with_suffix(".tmp")
    with temp.open("w",encoding="utf-8",newline="\n") as destination:
        json.dump(payload,destination,ensure_ascii=False,separators=(",",":"))
        destination.write("\n")
    temp.replace(path)


def digest(path):
    with path.open("rb") as file:
        return file_digest(file,"sha256").hexdigest()


def gpu():
    try:
        output=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,memory.used,utilization.gpu",
                           "--format=csv,noheader,nounits"],text=True,timeout=8).strip().splitlines()[0]
        name,*values=output.split(", ")
        return {"name":name,**dict(zip(("total_mib","device_used_mib","utilization_pct"),map(int,values)))}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


class Archive:
    def __init__(self,root,fps):
        expected=read(root/"integration"/"field-seal.json")["frozen_input_files"]
        self.hashes={name:digest(root/name) for name in expected}
        if expected!=self.hashes:
            raise ValueError("Existing field cache did not match its seal")
        self.gray=np.load(root/"gray.npy",mmap_mode="r")
        rows=[json.loads(row) for row in (root/"detections.jsonl").read_text(encoding="utf-8").splitlines()]
        expected_ticks=[t for t in range(12301) if t%2==0 or t%5==0]
        if [r[0] for r in rows]!=expected_ticks or len(rows)!=len(self.gray):
            raise ValueError("Expected complete 2/5 FPS observation grids")
        self.rows=[(t/10,i,tracks) for i,(t,tracks) in enumerate(rows) if t%(10//fps)==0]
        self.masks={k:np.load(root/f"zones-{k}.npy") for k in CAMS}
        self.capture=read(root/"capture.json")


def motion_segments(frames,links,fps,cfg,mask,mode):
    table=indexed(frames)
    timings=[]
    motions=[]
    stats=Counter()
    for chain,availability in trajectories(frames,links):
        series=[table[n] for n in chain]
        times=np.array([frames[f].t for f,_ in series])
        rows=np.array([frames[f].boxes[j] for f,j in series])
        centers=(rows[:,:2]+rows[:,2:4])/2
        wide=np.maximum(15,rows[:,2]-rows[:,0])
        gaps=np.diff(times)
        movement=np.linalg.norm(np.diff(centers,axis=0),axis=1)
        candidates=np.flatnonzero((movement>=np.maximum(3.,.065*wide[1:]))&
                                    (movement/gaps>=.20*wide[1:]))
        stats["path_count"]+=1
        stats["linked_detections"]+=len(rows)
        stats["gap_links"]+=int((gaps>1/fps+.01).sum())
        stats["gap_seconds"]+=float(np.maximum(0,gaps-1/fps).sum())
        latencies=np.asarray(availability)-times[1:]
        timings.extend(latencies.tolist())
        if not len(candidates):
            continue
        clusters=np.split(candidates,np.flatnonzero(np.diff(times[candidates])>3.0)+1)
        for cluster in clusters:
            if len(cluster)<3:
                continue
            left,right=int(cluster[0]),int(cluster[-1]+1)
            span=np.linalg.norm(np.ptp(centers[left:right+1],axis=0))
            if span<max(13.,.34*np.median(wide[left:right+1])):
                continue
            # Pause evidence on the same track permits a parking candidate; a
            # camera disappearance alone remains a local loss.
            end=right
            for index in range(right+1,len(times)):
                if times[index]-times[right]>2.0 or np.linalg.norm(centers[index]-centers[right])>.12*wide[right]:
                    break
                end=index
            start=left
            for index in range(left-1,-1,-1):
                if times[left]-times[index]>1.0 or np.linalg.norm(centers[index]-centers[left])>.12*wide[left]:
                    break
                start=index
            still=times[end]-times[right]>=.75
            terminated=end==len(times)-1
            if mode=="offline":
                event_clock=float(times[end])
            else:
                # The pause segment can still grow within its three-second open tail.
                horizon=3.+cfg["commit_lag_s"]+cfg["window_stride_s"]
                if mode=="immediate":
                    horizon=3.+cfg["max_gap_s"]
                event_clock=float(max(times[end]+horizon,max(availability[start:end] or [times[end]])))
            if still:
                end_kind="STILL"
            elif terminated:
                end_kind="LOST"
                if mode!="offline":
                    event_clock=max(event_clock,float(times[end])+cfg["endpoint_followup_s"])
            else:
                end_kind="CONTINUED"
            local_path=[(float(t),row.tolist()) for t,row in zip(times[start:end+1],rows[start:end+1])]
            report={"path":local_path,"reason":end_kind,"decision_s":event_clock,
                    "first_s":float(times[start]),"last_s":float(times[end])}
            route,doubt,due=classify(report,mask)
            access=max(event_clock,due or event_clock)
            if mode!="offline" and times[start]<cfg["calibration_s"]:
                route,doubt,due="UAU","MAP_NOT_CAUSALLY_AVAILABLE_FOR_SEGMENT",None
            report.update({"route":route,"route_status":doubt,"available_s":access,
                           "proposal_s":max(access,due) if due is not None and access<=1230 else None,
                           "gap_links":int((gaps[start:end]>1/fps+.01).sum())})
            motions.append(report)
    stats["movement_segments"]=len(motions)
    stats["moving_route_status"]=dict(Counter(r["route_status"] for r in motions))
    stats["movement_duration_median_s"]=float(np.median([r["last_s"]-r["first_s"] for r in motions])) if motions else None
    stats["moving_gap_links"]=sum(r["gap_links"] for r in motions)
    stats["link_delay_p50_p95_p99_s"]=np.percentile(timings,[50,95,99]).tolist() if timings and mode!="offline" else None
    return motions,dict(stats)


def augmented_count(frames,gray,camera,fps,cfg):
    """Local estimated count at each audit clock using only past and current pixels."""
    samples=[]
    for k,f in enumerate(frames):
        if abs(f.t%cfg["counts_sample_s"])>1e-6:
            continue
        pixel_hints=[]
        if k>0:
            past=frames[k-1]
            gap=f.t-past.t
            bright_change=abs(float(np.median(gray[f.gray_index,camera]))-
                              float(np.median(gray[past.gray_index,camera])))
            for j,row in enumerate(past.boxes):
                native_velocity=past.velocity[j]
                if (past.stationary[j] or np.linalg.norm(native_velocity)<.24*past.w[j] or
                    gap>cfg["causal_fill_age_s"] or bright_change>17):
                    continue
                guess=np.r_[native_velocity*gap,native_velocity*gap]+row[:4]
                if any(iou(guess,b[:4])>.25 for b in f.boxes):
                    continue
                delta=flow(gray[past.gray_index,camera],gray[f.gray_index,camera],row)
                if delta is None or native_velocity@delta<=0 or not .045*past.w[j]<=np.linalg.norm(delta)<=past.w[j]:
                    continue
                translated=row[:4]+np.tile(delta,2)
                if translated[:2].min()<1 or (translated[2:]>=[863,485]).any():
                    continue
                if any(iou(translated,b[:4])>.20 for b in f.boxes) or any(iou(translated,b)>.35 for b in pixel_hints):
                    continue
                pixel_hints.append(translated)
        samples.append({"t":f.t,"observed":len(f.boxes),"pixel_support_only":len(pixel_hints)})
    return samples


def verify_checkpoint(config,out):
    checkpoint=out/"session.json"
    if checkpoint.exists():
        if read(checkpoint)!=config:
            raise ValueError("Incompatible data/code/config hash for checkpoint")
    else:
        save(checkpoint,config)


def camera_run(archive,cfg,out,fps,k,include):
    cam=CAMS[k]
    frames=frame_features(archive.rows,archive.gray,k,fps)
    start=perf_counter()
    incoming,diag=make_edges(frames,archive.gray,k,fps,cfg)
    perf={"graph_build_s":perf_counter()-start,"graph_peak_rss_mib":psutil.Process().memory_info().rss/2**20}
    samples=augmented_count(frames,archive.gray,k,fps,cfg)
    for mode in include:
        path=out/f"{cam}-{mode}.json"
        if path.exists():
            continue
        cp=out/f"{cam}-{mode}-checkpoint.json"
        checkpoint=read(cp) if cp.exists() else None
        begin=perf_counter()
        links=fit(frames,incoming,fps,cfg,mode,checkpoint,partial(save,cp))
        solve=perf_counter()-begin
        movements,stats=motion_segments(frames,links,fps,cfg,archive.masks[cam],mode)
        save(path,{"camera":cam,"mode":mode,"graph":diag,"statistics":stats,
            "movements":movements,"samples":samples,
            "runtime":{**perf,"assignment_s":solve,"rss_after_mib":psutil.Process().memory_info().rss/2**20}})
        print(f"{fps} FPS {cam} {mode}: {stats['movement_segments']} segments, {solve:.2f}s",flush=True)


def run(archive,out,fps):
    out.mkdir(parents=True,exist_ok=True)
    cv.setNumThreads(2)
    started=perf_counter()
    cfg=read(ROOT/"protocol.json")
    before=gpu()
    store=Archive(archive,fps)
    settings={"fps":fps,"protocol":digest(ROOT/"protocol.json"),"input":store.hashes,
              "code":{k:digest(ROOT/k) for k in ("core.py","run_field.py")}}
    verify_checkpoint(settings,out)
    for idx,cam in enumerate(CAMS):
        if not all((out/f"{cam}-{mode}.json").exists() for mode in MODES):
            camera_run(store,cfg,out,fps,idx,MODES)
    files={f"{cam}-{mode}.json":digest(out/f"{cam}-{mode}.json") for cam in CAMS for mode in MODES}
    save(out/"seal.json",{"results":files,"config":settings,"camera_keys":CAMS,"samples":len(store.rows),
         "environment":{"opencv":cv.__version__,"host_total_mib":psutil.virtual_memory().total/2**20,
                        "wall_s_this_invocation":perf_counter()-started,"gpu_before":before,"gpu_after":gpu(),
                        "local_graph_device":"CPU; detector cache already computed","cached_detector":store.capture}})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("fps",type=int,choices=(2,5))
    run(**vars(cli.parse_args()))
