"""Frozen detector, multi-crop partial evidence, segmentation and short causal support."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from ultralytics import YOLO, __version__ as yolo_version

from native import CAMS,TIMES,SIZE,read
sys.path.append(str(Path(__file__).resolve().parent.parent/"study-direct-count"))
from recheck import overlap as box_overlap, same_frame as boxes_match, SETTINGS

PRIMARY_SHA = "5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5"
W,H = SIZE
METHODS = ("native_full","native_tiles","partial","partial_mask","past_partial","motion_separated")
PREVIOUS_IOU = .45
MASK_COVERAGE = .28


def overlap(a,b):
    return box_overlap(np.asarray(a),np.asarray(b))


def same_frame(a,b):
    return boxes_match(np.asarray(a),np.asarray(b))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def infer(model, images, confidence=.25, masks=False):
    prediction = model.predict(images,device=0,verbose=False,
        **(SETTINGS | {"conf":confidence,"retina_masks":masks}))
    out=[]
    for result in prediction:
        detections = [{"box":b.tolist(),"score":float(s),"class":int(c)} for b,s,c in zip(
            result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy(),result.boxes.cls.cpu().numpy(),strict=True)]
        if masks and result.masks is not None:
            for row,mask in zip(detections,result.masks.data.cpu().numpy(),strict=True):
                row["mask"] = mask.astype(np.uint8)
        out.append(detections)
    return out


def augment(anchor, supplement):
    kept = list(anchor)
    for row in sorted(supplement,key=lambda x:-x["score"]):
        if not any(same_frame(row["box"],a["box"]) for a in kept):
            kept.append(row)
    return kept


def high_resolution(model,img):
    crop_w=round(.55*W)
    left_edges=(0,(W-crop_w)//2,W-crop_w)
    crops=[img[:,x:x+crop_w].copy() for x in left_edges]
    predictions=infer(model,[img,*crops])
    direct=predictions[0]
    tiled=[]
    for x,rows in zip(left_edges,predictions[1:],strict=True):
        for row in rows:
            l,t,r,b=row["box"]
            if (x and l<4) or (x+crop_w<W and r>crop_w-4):
                continue
            tiled.append(row | {"box":[l+x,t,r+x,b]})
    return direct,augment(direct,tiled)


def partial_candidates(model,img,baseline):
    # Two sets of overlapping views expose different vehicle parts. A second
    # observation must agree before an independent candidate can be emitted.
    views = [(0,0,.58,.72),(.42,0,1,.72),(0,.28,.58,1),(.42,.28,1,1),
             (0,0,.48,1),(.26,0,.74,1),(.52,0,1,1)]
    bounds=[np.array([a*W,b*H,c*W,d*H]).round().astype(int) for a,b,c,d in views]
    predictions=infer(model,[img[t:b,l:r].copy() for l,t,r,b in bounds],confidence=.12)
    fragments=[]
    for j,(bound,rows) in enumerate(zip(bounds,predictions,strict=True)):
        l,t,r,b=map(int,bound)
        for row in rows:
            x,y,u,v=row["box"]
            if min(u-x,v-y)<8:
                continue
            clipped=((l>0 and x<4) or (t>0 and y<4) or (r<W and u>r-l-4) or (b<H and v>b-t-4))
            edge=x+l<8 or y+t<8 or u+l>W-8 or v+t>H-8
            fragments.append(row | {"box":[x+l,y+t,u+l,v+t],"view":j,
                                    "clipped":clipped,"panel_edge":edge})
    supported=[]
    for row in fragments:
        if row["clipped"] or any(same_frame(row["box"],p["box"]) for p in baseline):
            continue
        matches=[a for a in fragments if a["view"]!=row["view"]
                 and overlap(row["box"],a["box"])[0]>=.50]
        if not matches:
            continue
        # A weak semantic vehicle detection at two crop scales is a part
        # hypothesis. Keep the most complete single box, never count pieces.
        supported.append(row | {"fragment_support":[a["box"] for a in matches]})
    return supported


def corroborate(candidates,masks,baseline):
    used=set()
    confirmed=[]
    for candidate in sorted(candidates,key=lambda x:-x["score"]):
        left,top,right,bottom=np.clip(np.array(candidate["box"]).astype(int),[0,0,0,0],[W,H,W,H])
        for i,instance in enumerate(masks):
            if i in used or "mask" not in instance or any(same_frame(instance["box"],p["box"]) for p in baseline):
                continue
            if overlap(instance["box"],candidate["box"])[0] < .30:
                continue
            patch=instance["mask"][top:bottom,left:right]
            if not patch.size or float(patch.mean())<MASK_COVERAGE:
                continue
            confirmed.append(candidate | {"mask_cover":float(patch.mean())})
            used.add(i)
            break
    return confirmed


def association(current,earlier):
    costs=np.ones((len(current),len(earlier)))
    for i,x in enumerate(current):
        for j,y in enumerate(earlier):
            costs[i,j]=1-overlap(x["box"],y["box"])[0]
    return {i:j for i,j in zip(*linear_sum_assignment(costs)) if costs[i,j]<=1-PREVIOUS_IOU}


def trace(rows,earlier,oldest,image):
    first=association(rows,earlier)
    second=association(earlier,oldest)
    details=[]
    for i,row in enumerate(rows):
        state="UNKNOWN"
        signal=None
        l,t,r,b=np.array(row["box"])
        if i in first and first[i] in second:
            boxes=np.array([oldest[second[first[i]]]["box"],earlier[first[i]]["box"],row["box"]])
            points=np.column_stack(((boxes[:,0]+boxes[:,2])/2,boxes[:,3]))
            vectors=np.diff(points,axis=0)
            speeds=np.linalg.norm(vectors,axis=1)/max(12.,r-l)
            if max(speeds)<=.045:
                state="STATIONARY_SHORT"
            elif min(speeds)>.075 and np.dot(vectors[0],vectors[1])>0:
                state="MOVING"
                signal={"speed":float(np.mean(speeds)),
                        "growth":float((boxes[-1,2]-boxes[-1,0]) / max(8, boxes[0,2]-boxes[0,0])),
                        "heading":(vectors.sum(axis=0)/max(1,np.linalg.norm(vectors.sum(axis=0)))).tolist()}
        coords=np.clip(np.array([l+.16*(r-l),t+.23*(b-t),r-.16*(r-l),t+.70*(b-t)]).astype(int),
                       [0,0,0,0],[W,H,W,H])
        x,y,u,v=coords
        patch=image[y:v,x:u]
        if signal is not None and patch.size:
            hsv=cv.cvtColor(patch,cv.COLOR_BGR2HSV)
            hist=cv.calcHist([hsv],[0,1],None,[8,4],[0,180,0,256]).ravel()
            signal["hist"]=(hist/max(1,hist.sum())).tolist()
        details.append(row | {"motion":state,"signal":signal})
    return details


def pixel_consistent(left,right):
    a,b=left["signal"],right["signal"]
    if a is None or b is None or "hist" not in a or "hist" not in b:
        return False
    ratio=a["speed"]/b["speed"]
    # Current motion only. Require complementary apparent size and direction,
    # comparable normalized motion, and independently compatible color.
    hist=float(np.sqrt(np.asarray(a["hist"])*np.asarray(b["hist"])).sum())
    opposite=float(np.dot(a["heading"],b["heading"])) < -.6
    growth=(a["growth"]-1)*(b["growth"]-1)<-.015
    return .67<=ratio<=1.5 and opposite and growth and hist>=.95


def current_pairs(cameras):
    candidates=[]
    for a,b in combinations(CAMS,2):
        for i,l in enumerate(cameras[a]):
            for j,r in enumerate(cameras[b]):
                if l["class"]==r["class"] and pixel_consistent(l,r):
                    candidates.append(((a,i),(b,j)))
    appearances={k:sum(k in pair for pair in candidates) for pair in candidates for k in pair}
    return [pair for pair in candidates if all(appearances[k]==1 for k in pair)]


def run(native,weights,seg,output):
    weight_hash=digest(weights)
    if weight_hash!=PRIMARY_SHA:
        raise ValueError("Frozen YOLOv8m weight checksum mismatch")
    model,mask_model=YOLO(str(weights)),YOLO(str(seg))
    data=[]
    total=0
    t0=perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for t in TIMES:
        cameras={}
        for cam in CAMS:
            ids=[max(0,t*2-lag) for lag in (2,1,0)]
            oldest,earlier,current=[read(native/f"{cam}-{n:04d}.png") for n in ids]
            full,tiled=high_resolution(model,current)
            proposals=partial_candidates(model,current,tiled)
            part=augment(tiled,proposals)
            masks=infer(mask_model,[current],confidence=.20,masks=True)[0]
            mask_checked=augment(tiled,corroborate(proposals,masks,tiled))
            prior=get_previous(model,earlier,oldest) if t else ([],[])
            prev,old=prior
            backed=association(mask_checked[len(tiled):],prev) if t else {}
            temporal=tiled+[row for i,row in enumerate(mask_checked[len(tiled):]) if i in backed]
            tracing=trace(temporal,prev,old,current) if t else [
                row | {"motion":"UNKNOWN","signal":None} for row in temporal]
            # Motion separation describes the evidence, it never fabricates a
            # stationary vehicle when a current candidate is absent.
            stable=augment(tiled,[row for row in tracing[len(tiled):] if row["motion"]!="UNKNOWN"])
            cameras[cam]={"counts":dict(zip(METHODS,map(len,(full,tiled,part,mask_checked,temporal,stable)),strict=True)),
                          "partial_support":part[len(tiled):],
                          "mask_support":mask_checked[len(tiled):],
                          "motion_boxes":tracing}
        matches=current_pairs({cam:cameras[cam]["motion_boxes"] for cam in CAMS})
        data.append({"time_s":t,"cameras":cameras,"current_match_candidates":matches})
        total+=3
        if total%60==0:
            print(f"{total}/372 panel samples ({perf_counter()-t0:.1f}s)",flush=True)
    payload={"settings":{"detection":SETTINGS,"primary_hash":weight_hash,"seg_hash":digest(seg),
                          "partial_conf":.12,"independent_mask_conf":.20,"mask_coverage":MASK_COVERAGE,
                          "history_s":[.5,1.],"match_iou":PREVIOUS_IOU},
             "execution":{"seconds":perf_counter()-t0,"peak_torch_mib":torch.cuda.max_memory_allocated()/2**20,
                          "processed_panel_samples":total,"gpu":torch.cuda.get_device_name(),
                          "ultralytics":yolo_version,"torch":torch.__version__},"rows":data}
    output.write_text(json.dumps(payload,indent=2)+"\n",encoding="utf-8")


def get_previous(model,earlier,oldest):
    # Re-use frozen current-view high-confidence anchors for both historical
    # frames. No future recovery or retained long-term tracks.
    return tuple(high_resolution(model,image)[1] for image in (earlier,oldest))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("native","weights","seg","output"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
