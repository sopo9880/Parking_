"""Post-evaluation against count-only history, plus unlabeled field descriptor diagnostics."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from associate85 import Links, NAMES, choices, global_key
from features85 import RULE, norm
from frames82 import VIEWS, save
from observe83 import checksum, load


def errors(y,p):
    d=np.asarray(p)-np.asarray(y)
    return {"n":int(d.size),"mae":float(np.abs(d).mean()),"rmse":float(np.sqrt(np.square(d).mean())),
            "exact":float((d==0).mean()),"under":float((d<0).mean()),"over":float((d>0).mean())}


def history(csv_path,r81,r82,association):
    index=load(r81/"historical"/"historical-points.json")
    times=set.intersection(*[{v["tick"] for v in index[cam]["historical"]} for cam in VIEWS])
    with csv_path.open(encoding="utf-8-sig",newline="") as f:
        lines=list(csv.DictReader(f))
    def tick(value):
        if ":" not in value:
            return round(2*float(value))
        s=0
        for component in value.split(":"):
            s=s*60+float(component)
        return round(s*2)
    t_idx={tick(r["timestamp"]):r for r in lines}
    timeline=load(association/"summary-timeline.json")
    span=[t for t in sorted(times & set(t_idx)) if t<len(timeline)]
    if not span:
        raise ValueError("Historical audit could not match panel clocks")
    cams=[f"cctv{i}_count" for i in (1,2,3)]
    panel=[[int(t_idx[t][k]) for t in span] for k in cams]
    unique=[int(t_idx[t]["ground_truth_unique_vehicle_count"]) for t in span]
    occ=[int(t_idx[t]["ground_truth_occupied_space_count"]) for t in span]
    canon=load(r81/"historical"/"metrics.json")
    stored_hash=canon.get("historical_sha256")
    frozen=r82/"legacy-native-final-roi-parity.json"
    legacy=load(frozen) if frozen.exists() else {}
    print(f"{len(span)} exact historic ticks; expected R81 file hash: {bool(stored_hash)}",flush=True)
    sums=np.sum(panel,axis=0)
    return {"csv_sha256":checksum(csv_path),"matches_frozen_r81_hash":stored_hash==checksum(csv_path) if stored_hash else None,
       "raw_rows":len(lines),"aligned_samples":len(span),"span_seconds":[span[0]/2,span[-1]/2],
       "strict_blackout_holdout_samples":sum(any(a<=t<b for a,b in RULE["timeline"]["holdout"]) for t in span),
       "panel_annotations_agree_with_R81":all(all(k["truth"]==panel[i][span.index(k["tick"])]
          for k in index[cam]["historical"] if k["tick"] in span) for i,cam in enumerate(VIEWS)),
       "scoped_unique_equals_occupied_rows":int(np.sum(np.array(unique)==occ)),
       "annotation_overlap_rows":sum(bool(t_idx[t]["overlap_cctv"].strip()) for t in span),
       "reference_panel_sum_minus_unique":dict(sorted(Counter(map(int,sums-unique)).items())),
       "manual_panel_sum_vs_historical_unique":errors(unique,sums),
       "panel_direct":{cam:errors(panel[i],[timeline[t]["direct"][i] for t in span]) for i,cam in enumerate(VIEWS)},
       "direct_sum_vs_historical_unique":errors(unique,[sum(timeline[t]["direct"]) for t in span]),
       "observed_plus_local_estimate_sum_vs_historical_unique":errors(unique,[sum(timeline[t]["confirmed"])+sum(timeline[t]["inferred"]) for t in span]),
       "method_vs_historical_unique":{key:errors(unique,[timeline[t]["counts"][key] for t in span]) for key in NAMES},
       "review_envelope_contains_historical_unique":sum(timeline[t]["conditional_envelope"][0]<=y<=timeline[t]["conditional_envelope"][1]
          for t,y in zip(span,unique,strict=True)),
       "R76_scope":"Legacy supported-space occupancy and configured ROIs; global identity counting metric not comparable",
       "R76_offline_replay_artifact_available":bool(legacy),
       "reference_scope_uncertainty":"History includes aggregate unique, panel and occupied counts but no cross-camera vehicle identity labels, sensor timestamp offsets, verified lot coverage, or attribution of missed detections. Count-only comparison cannot verify matches."}


def field_features(root):
    raw=load(root/"appearance-index.json")
    groups=defaultdict(list)
    current=defaultdict(list)
    with np.load(root/"appearance.npz") as source:
        vec={k:source[k].copy() for k in source.files}
    for i,r in enumerate(raw):
        groups[(r["camera"],r["id"])].append(i)
        current[(r["camera"],r["frame"])].append(i)
    chosen=[]
    for indexes in groups.values():
        for end in range(3,len(indexes),3):
            probe=indexes[end]
            prior=[i for i in indexes[max(0,end-6):end] if 0 < raw[probe]["frame"]-raw[i]["frame"]<=60]
            moment=raw[probe]
            if len(prior)<3 or not any(l<=moment["frame"]<r for l,r in RULE["timeline"]["holdout"]):
                continue
            alts=[i for i in current[(moment["camera"],moment["frame"])] if i!=probe and raw[i]["class"]==moment["class"]]
            if alts:
                chosen.append((probe,prior,alts))
    return {"pairs":len(chosen),"label_scope":"Same-camera tracker pseudo-identities and co-occurring alternative IDs; not independent truth.",
       "models": {model:compare(values,raw,chosen) for model,values in vec.items()}}


def compare(vec,raw,samples):
    summary={}
    for key,keep in (("all",lambda x:True),("small_box",lambda r:r["box"][3]-r["box"][1]<32),
                     ("bright_proxy",lambda r:r["reflective_pixels_proxy"]>=.10)):
        values=[]
        for q,prior,alts in samples:
            if keep(raw[q]):
                negative=max(float(vec[q]@vec[i]) for i in alts)
                values.append((float(vec[q]@vec[prior[-1]]),float(vec[q]@norm(vec[prior].mean(axis=0))),negative))
        if values:
            steps=np.array(values)
            summary[key]={"n":len(values),"median_single_multi_negative":np.median(steps,axis=0).tolist(),
                "fraction_positive_beats_hard_negative_single":float((steps[:,0]>steps[:,2]).mean()),
                "fraction_positive_beats_hard_negative_multi":float((steps[:,1]>steps[:,2]).mean())}
        else:
            summary[key]={"n":0}
    return summary


def regression():
    x,y,z=(0,1),(1,2),(2,3)
    test=Links()
    assert test.add(x,y,1,.95,"synthetic")
    assert not test.add(y,z,2,.94,"synthetic chained identity rejected")
    assert not test.add(x,(0,9),2,.96,"synthetic same camera rejected")
    assert test.remove(x,3,"evaluation rollback")==y and not test.active
    assert global_key(x).startswith("L-1.")
    options={(x,y):{"joint":.87},(x,(1,4)):{"joint":.84}}
    assert choices(options,.85,.045)=={}, "near competitor should prevent a merge even if below absolute gate"
    return {"disjoint_no_chains":True,"same_camera_rejected":True,"rollback_preserves_local_identity":True,
            "near_threshold_competitor_prevents_merge":True,
            "limitations":"Unit conditions. Prior 38 sequence scenarios and visibility trials replay separately."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("history","r81","r82","root"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    save(a.root/"field-evaluation.json",{"aggregate":history(a.history,a.r81,a.r82,a.root/"association-audited"),
      "appearance":field_features(a.root/"appearance"),"identity_controls":regression(),"id_precision":None,"id_recall":None,"idf1":None})
