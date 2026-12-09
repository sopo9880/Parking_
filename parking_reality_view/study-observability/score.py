"""Ground-truth evaluation after checking the sealed inference hash."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from field import CAMS,read_records,save
from seal import KEYS, read,sha


def parse_time(value):
    sec=0.
    for part in value.split(":"):
        sec=sec*60+float(part)
    return round(2*sec)


def score(estimate,truth):
    error=np.asarray(estimate)-np.asarray(truth)
    return {"mae":float(np.abs(error).mean()),"rmse":float(np.sqrt(np.square(error).mean())),
        "exact":float(np.mean(error==0)),"max_error":int(np.max(np.abs(error))),
        "last_error":int(error[-1]),"signed_vehicle_sample_error":int(error.sum())}


def binary(found,positive):
    tp=sum(x and y for x,y in zip(found,positive,strict=True))
    fp=sum(x and not y for x,y in zip(found,positive,strict=True))
    total=sum(positive)
    return {"true_positive":tp,"false_positive":fp,"precision":tp/(tp+fp) if tp+fp else None,
        "recall":tp/total,"stationary_interval_false_rate":fp/(len(positive)-total)}


def inspect_initial(a):
    records={}
    for cam in CAMS:
        boxes=[len(r["direct"]) for r in read_records(a.r82/"full-v8m"/f"{cam}.jsonl") if r["frame"]<60]
        records[cam]={"first":boxes[0],"min":min(boxes),"max":max(boxes),"median":float(np.median(boxes))}
        records[cam]["samples"]=boxes
    sums=np.sum([z.pop("samples") for z in records.values()],axis=0)
    return {"prefix_seconds":30,"last_sample_seconds":29.5,"samples":len(sums),"per_camera":records,"initial_panel_sum":int(sums[0]),
        "min_sum":int(sums.min()),"max_sum":int(sums.max()),"median_sum":float(np.median(sums)),
        "q25_q75_sum":np.quantile(sums,[.25,.75]).tolist(),"initial_sum_frequency":int(np.count_nonzero(sums==sums[0])),
        "note":"Only detector-count audit; no initializer tuning. Actual count can change within the prefix or be incompletely observed."}


def run(a):
    seal=read(a.root/"seal.json")
    path=a.root/"sealed.json"
    if sha(path)!=seal["sha256"]:
        raise ValueError("Sealed observations changed")
    rows=read(path)
    with a.history.open(encoding="utf-8-sig",newline="") as f:
        labels=[(parse_time(r["timestamp"]),int(r["ground_truth_unique_vehicle_count"])) for r in csv.DictReader(f)]
    if labels[0]!=(0,seal["input_seed"]) or len(labels)!=len(rows)+1:
        raise ValueError("Initial seed or history scope differs")
    actual=[]
    delta=[]
    local=[]
    for i,(record,(tick,y)) in enumerate(zip(rows,labels[1:],strict=True)):
        if tick!=record["tick_2hz"]:
            raise ValueError("Scope/tick mismatch")
        change=y-labels[i][1]
        actual.append(y)
        delta.append(change)
        local.append(record|{"truth":y,"truth_delta":change})
    positive=[d!=0 for d in delta]
    estimates={}
    for k in KEYS:
        signed=[r["sign"][k] for r in rows]
        tp=sum(p is not None and (d>0 and p>0 or d<0 and p<0) for p,d in zip(signed,delta,strict=True))
        predicted=sum(x is not None for x in signed)
        estimates[k]={"unsigned":binary([r["active"][k] for r in rows],positive),"direction_correct":tp,
            "direction_proposals":predicted,"direction_precision":tp/predicted if predicted else None,
            "direction_recall":tp/sum(positive) if k in "DEF" else None,
            "change_magnitude_exact":sum(p is not None and p==d for p,d in zip(signed,delta,strict=True) if d!=0),
            "erroneous_signed_proposals_on_no_change":sum(p is not None and d==0 for p,d in zip(signed,delta,strict=True)),
            "direction_unknown_fraction":1-predicted/len(rows),
            "experimental_count_histogram":dict(Counter(r["experimental_count"][k] for r in rows)) if k in "DEF" else None,
            "experimental_trace":score([r["experimental_count"][k] for r in rows],actual) if k in "DEF" else None}
        if k in "ABC":
            estimates[k]["unsigned_decimated_2hz"]=binary([r["2hz_abc"][k] for r in rows],positive)
    changes=[j for j,d in enumerate(delta) if d]
    stable=[j for j,d in enumerate(delta) if not d]
    strength=np.asarray([r["pixel_motion_strength"] for r in rows])
    nt=np.arange(len(rows))/len(rows)
    rel=(strength-strength.min())/max(float(strength.max()-strength.min()),.0001)
    distance=np.abs(nt[changes,None]-nt[stable][None,:]) + np.abs(rel[changes,None]-rel[stable][None,:])
    left,right=linear_sum_assignment(distance)
    matched=[(changes[i],stable[j]) for i,j in zip(left,right,strict=True)]
    sanity_pairs=[{"changed_index":x,"no_change_index":y} for x,y in matched]
    save(a.root/"truth-review-local.json",{"intervals":local,"matches":sanity_pairs})
    paired={k:{"positive_active":sum(rows[x]["active"][k] for x,y in matched),
        "matched_no_change_active":sum(rows[y]["active"][k] for x,y in matched)} for k in KEYS}
    made=[]
    for j,(index,_) in enumerate(matched,1):
        r=local[index]
        made.append({"anonymous_change_case":j,"direction_of_historical_change":("increase" if r["truth_delta"]>0 else "decrease"),
             "historical_change_magnitude":abs(r["truth_delta"]),"active_methods":[k for k in KEYS if r["active"][k]],
             "image_signs_DEF":{k:r["sign"][k] for k in "DEF"},"actual_vehicle_event":"UNVERIFIED"})
    result={"seal":seal,"history":{"samples":len(rows),"changed":len(changes),"unchanged":len(stable),
        "scope":"Adjacent 10-second aggregate labels; do not establish physical events, identical vehicles or exact event times.",
        "fixed_18":score([18]*len(rows),actual),"actual_physical_event_precision":None,"actual_physical_event_recall":None},
       "algorithms":estimates,"blind_matched":{"changed":len(changes),"no_change_matched":len(matched),
          "median_time_distance_seconds":float(np.median([abs(x-y)*10 for x,y in matched])),
          "count_by_algorithm":paired,"person_reviews_completed":0},
       "per_change_without_cctv_details":made,"initial_observation":inspect_initial(a),
       "motion_stage":read(a.root/"motion"/"metrics.json"),"mask_stage":read(a.root/"masks"/"metrics.json")}
    extra=a.root/"adaptive"/"metrics.json"
    if extra.is_file():
        result["adaptive_segmentation"]=read(extra)
    save(a.out,result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","history","r82","out"):
        p.add_argument(k,type=Path)
    run(p.parse_args())
