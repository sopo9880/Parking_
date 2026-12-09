"""Paired OSNet native-resolution crop audit, without changing the registered threshold."""
import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import onnxruntime as ort

from features85 import crop, norm, tensor
from frames82 import INDICES, geometry, native_frames, panel_quads, save
from observe83 import load

GATE=load(Path(__file__).with_name("protocol.json"))["thresholds"]["reid_osnet"]


def run(a):
    early=perf_counter()
    previous=a.r85
    raw=load(previous/"appearance"/"appearance-index.json")
    options=ort.SessionOptions()
    options.intra_op_num_threads=3
    options.log_severity_level=3
    model=ort.InferenceSession(str(previous/"weights"/"vehicle-osnet.onnx"),sess_options=options,
                               providers=["CPUExecutionProvider"])
    name=model.get_inputs()[0].name
    pairs=load(previous/"association-audited"/"review-diagnostics.json")
    latest={}
    requests=defaultdict(list)
    sample=[]
    cursor=0
    ordered=sorted(range(len(raw)),key=lambda i:raw[i]["frame"])
    for row in sorted(pairs,key=lambda x:x["frame"]):
        t=row["frame"]
        while cursor<len(ordered) and raw[ordered[cursor]]["frame"]<=t:
            i=ordered[cursor]
            latest[raw[i]["camera"],raw[i]["id"]]=i
            cursor+=1
        left,right=[latest[tuple(k)] for k in row["locals"]]
        sample.append((left,right,row))
    for idx in {i for l,r,_ in sample for i in (l,r)}:
        requests[raw[idx]["frame"]].append(idx)
    quads=[panel_quads(np.asarray(load(a.monitor)["monitor_grid"]["grid_xy"]))[i] for i in INDICES]
    rect=[geometry(q)[:2] for q in quads]
    raw_gain=[]
    output={}
    stack=[]
    indices=[]
    def predict():
        if not stack:
            return
        x=tensor(stack,(208,208))
        data=model.run(None,{name:x})[0]
        for j,(i,gain) in enumerate(indices):
            output[i]=norm(data[j].ravel())
            raw_gain.append(gain)
        indices.clear()
        stack.clear()
    for t,img in enumerate(native_frames(a.video)):
        if t not in requests:
            continue
        masks={}
        for idx in requests[t]:
            feature=raw[idx]
            c=feature["camera"]
            M,(w,h)=rect[c]
            if c not in masks:
                masks[c]=cv.warpPerspective(img,M,(w,h))
            box=np.asarray(feature["box"])*[w/480,h/270,w/480,h/270]
            part=crop(masks[c],box)
            if part.size==0:
                continue
            stack.append(part)
            indices.append((idx,w*h/(480*270)))
            if len(stack)>=30:
                predict()
        if t%600==0:
            print(f"Native crop retrieval {t} ticks | {len(output)} crops",flush=True)
    predict()
    with np.load(previous/"appearance"/"appearance.npz") as source:
        base=source["osnet"]
    rows=[]
    for left,right,row in sample:
        if left not in output or right not in output:
            continue
        p=float(base[left]@base[right])
        n=float(output[left]@output[right])
        if abs(p-row["scores"]["appearance"])>.0002:
            raise ValueError("Archived score does not match recovered appearance pair")
        rows.append({"tick":row["frame"],"locals":row["locals"],"baseline":p,"native":n,
              "observations":[raw[i] for i in (left,right)]})
    score=np.asarray([[r["baseline"],r["native"]] for r in rows])
    delta=score[:,1]-score[:,0]
    a.out.mkdir(parents=True,exist_ok=True)
    save(a.out/"pairs-local.json",rows)
    save(a.out/"metrics.json",{"input_pairs":len(pairs),"compared_pair_rows":len(rows),"native_crops":len(output),
        "dimensions_by_panel":[d for _,d in rect],"native_pixels_over_480_270_median":float(np.median(raw_gain)),
        "base_and_native_max":score.max(axis=0).tolist(),"median_and_q95_delta":np.quantile(delta,[.5,.95]).tolist(),
        "baseline_gate_crossing":int(np.sum(score[:,0]>=GATE)),"native_gate_crossing":int(np.sum(score[:,1]>=GATE)),
        "gate":GATE,"reid_accuracy":None,
        "scope":"Same boxes from archived detector and same model. Single native warp from source and crop; source model and labels were not changed. No assertions of identity.",
        "elapsed_s":perf_counter()-early})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("video","monitor","r85","out"):
        p.add_argument(k,type=Path)
    run(p.parse_args())
