"""Frozen-detector precision/batch checks and native-rate synchronization audit."""
import argparse
from contextlib import closing
from pathlib import Path
import subprocess
from time import perf_counter

import cv2 as cv
import numpy as np
import torch

from detect82 import ARMS, CLASSES, iou, load_model, normalized
from frames82 import INDICES, VIEWS, geometry, native_frames, panel_quads, save
from observe83 import checksum, load
from features85 import RULE


def batch(video, weight, quads):
    rule = RULE["detector"]
    if checksum(weight) != rule["weights_sha256"]:
        raise ValueError("Detector weight differs from the registered SHA-256")
    transforms = [geometry(q)[:2] for q in quads]
    deck = []
    with closing(native_frames(video)) as source:
        for tick, frame in enumerate(source):
            if tick >= 1940:
                deck.append([cv.warpPerspective(frame, matrix, size) for matrix, size in transforms])
            if tick == 1943:
                break
    if len(deck) != 4:
        raise RuntimeError("Native diagnostic frames unavailable")
    arm = next(item for item in ARMS if item.name == "v8m")
    result = {}
    for precision in (32, 16):
        model = load_model(arm, weight)
        for images in (deck[0], sum(deck, [])):
            for confidence in (.25, .18):
                start = perf_counter()
                torch.cuda.reset_peak_memory_stats()
                predictions = model.predict(images, device="cuda", imgsz=960, conf=confidence, iou=.60,
                    classes=CLASSES, quantize=precision, verbose=False, agnostic_nms=False, max_det=150)
                torch.cuda.synchronize()
                fp16 = bool(model.predictor.model.fp16)
                if fp16 != (precision == 16):
                    raise RuntimeError("Backend precision did not match requested precision")
                rows = []
                for j, pred in enumerate(predictions[:3]):
                    boxes = [{"box":r[:4].tolist(),"score":float(r[4]),"class":int(r[5]),"evidence":"full"}
                             for r in pred.boxes.data.detach().cpu().float().numpy()]
                    rows.append(normalized(boxes, images[j], "native", quads[j]))
                ref = [315.5,54.535,414.5,95.436]
                hit = max(rows[2], key=lambda x:iou(x["box"],ref), default=None)
                result[f"fp{precision}_b{len(images)}_conf{confidence}"] = {
                    "actual_fp16":fp16,"counts":[len(r) for r in rows],
                    "target_score":hit["score"] if hit and iou(hit["box"],ref)>=.65 else None,
                    "timed_including_setup_ms":1000*(perf_counter()-start),
                    "cuda_peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20}
        del model
        torch.cuda.empty_cache()
    return {"fixed_source_tick":1940,"candidate_gate_diagnostic_only":.18,"settings":rule,"runs":result}


def audit_clock(video, quads):
    per_camera = dict.fromkeys(VIEWS)
    profiles = []
    for offset in (30,150,360,660,970,1160):
        raw = subprocess.check_output(["ffmpeg","-nostdin","-v","error","-ss",str(offset),
            "-i",str(video),"-t","4","-an","-vf","scale=960:540,format=gray","-f","rawvideo","pipe:1"])
        images = np.frombuffer(raw,np.uint8).reshape(-1,540,960)
        values = []
        for q in quads:
            target = np.float32([[0,0],[159,0],[159,89],[0,89]])
            matrix = cv.getPerspectiveTransform(np.float32(q), target)
            deck = np.array([cv.warpPerspective(img,matrix,(160,90))[12:-12,10:-10] for img in images],dtype=np.float32)
            dif = np.diff(deck,axis=0)
            dif -= np.median(dif,axis=(1,2),keepdims=True)
            values.append(np.mean(np.minimum(np.abs(dif),25),axis=(1,2)))
        profiles.append(values)
    for cam,name in enumerate(VIEWS):
        signal=np.concatenate([win[cam] for win in profiles])
        per_camera[name]={"sampled_native_transitions":len(signal),
          "diff_mae_quantiles":np.quantile(signal,[.1,.5,.9]).tolist(),
          "near_repeat_fraction":float(np.mean(signal<.40)),
          "near_repeat_floor_intensity_levels":.40}
    lags={}
    for a,b in ((0,1),(0,2),(1,2)):
        best=[]
        for win in profiles:
            x,y=win[a],win[b]
            scores=[]
            for k in range(-36,37):
                i,j=(x[-k:],y[:k]) if k<0 else ((x[:-k],y[k:]) if k else (x,y))
                corr=float(np.corrcoef(i,j)[0,1]) if i.std()>1e-6 and j.std()>1e-6 else 0.
                scores.append((corr,k))
            corr,k=max(scores)
            best.append({"webcam_frame_lag":k,"correlation":corr})
        lags[f"{VIEWS[a]}|{VIEWS[b]}"]=best
    return {"windows":len(profiles),"seconds_per_window":4,
      "physical_camera_capture_offset_seconds":None,"independent_sensor_timestamps":False,
      "camera_proxy":per_camera,"unmatched_scene_motion_correlation":lags,
      "meaning":"Image-change and near-repeat proxies on the shared monitor clock. Similar changes can arise from the webcam, reflections, or compression; they do not establish camera capture offsets."}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("video","weight","monitor","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("mode",choices=["batch","clock"])
    a=parser.parse_args()
    quads=[panel_quads(np.asarray(load(a.monitor)["monitor_grid"]["grid_xy"]))[i] for i in INDICES]
    save(a.out/f"{a.mode}.json", batch(a.video,a.weight,quads) if a.mode=="batch" else audit_clock(a.video,quads))
