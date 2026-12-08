"""Summarize development-only confidence/NMS behavior and accepted evidence."""
import argparse
import json
from pathlib import Path
from itertools import combinations
from collections import Counter

import numpy as np

from detect82 import iou
from frames82 import VIEWS,save
from score82 import hist_data


def profiles(root):
    d=hist_data([root/"dev"])
    evaluated=("r81","n_conf15","n_conf35","n_conf50","n_iou45","n_iou75","n1920","v26x")
    panels={}
    for tile in VIEWS:
        per_camera={}
        for name in evaluated:
            meta,subset=d[name]
            boxes=list(subset[tile].values())
            counter=Counter(str(q["class"]) for sample in boxes for q in sample)
            per_camera[name]={"images":len(boxes),"detections":sum(counter.values()),"per_class":counter,
                "overlap_pair_IoU_gt_065":sum(iou(x["box"],y["box"])>.65 for sample in boxes
                                               for x,y in combinations(sample,2))}
        raw=d["n_conf15"][1][tile]
        policy={"low_confidence_candidates":0,"firm_candidate_filter_accepts":0,"small_threshold_candidates":0}
        for frame in raw.values():
            for q in frame:
                _,y,_,b=q["box"]
                floor=.25 if q["class"]==2 else .35
                policy["low_confidence_candidates"]+=.15<=q["score"]<floor
                policy["firm_candidate_filter_accepts"]+=q["score"]>=floor
                policy["small_threshold_candidates"]+=(b-y)<16 and .15<=q["score"]<floor
        panels[tile]={"settings":per_camera,"example_class_size_policy_dev_only":policy}
    save(root/"confidence-development.json",{"source":"20 DEV panels/camera; counts and overlap are proxies only",
        "firm":"car score>=0.25; other road classes >=0.35; no direct creation for lower-confidence detections",
        "geometry":"Small candidates have height <16 px in 480x270 panel",
        "applied_to_validation":False,"views":panels})


def blocking(root):
    counts=json.loads((root/"count-timeseries.json").read_bytes())
    rng=np.random.default_rng(82)
    output={}
    for tile in VIEWS:
        p=counts[tile]
        truth=np.array(p["truth"])
        baseline=np.abs(np.array(p["counts"]["R81_direct_frozen"])-truth)
        results={}
        for key in ("v8m","v26m","v26s","sahi_overlap","esr2"):
            values=np.abs(np.array(p["counts"][key])-truth)
            blocks=np.asarray([np.arange(i,i+6)%len(truth) for i in range(len(truth))])
            resamples=blocks[rng.integers(0,len(truth),size=(3000,10))].reshape(3000,-1)[:,:len(truth)]
            improvement=1-values[resamples].mean(axis=1)/baseline[resamples].mean(axis=1)
            results[key]={"relative_mae_reduction":float(1-values.mean()/baseline.mean()),
              "descriptive_same_video_block_bootstrap_95pct":np.quantile(improvement,[.025,.975]).tolist()}
        output[tile]=results
    save(root/"within_video_intervals.json",{"replicates":3000,"block_length_historical_samples":6,
        "uncertainty_scope":"Descriptive within-video temporal resampling, no capture-level independence.",
        "views":output})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    root=p.parse_args().root
    profiles(root)
    blocking(root)
