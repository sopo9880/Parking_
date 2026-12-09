"""Association only. Historical parking counts and aisle maps are never loaded."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from association import VARIANTS,run_target
from prepare import FIELD,closest,field_cases,public_clips,public_targets,read
from synthetic import cases

# Inclusive endpoints assigned by inspecting the local CCTV contact sheets.
# Uncertain frames between the last definite detection and disappearance are ignored.
FIELD_WINDOWS={
    "replay_bright_1":(787.5,788.5),
    "replay_bright_2":(812.0,813.0),
    "replay_distant":(908.2,910.6),
}


def field_targets(root):
    for name,(clip,seeds) in field_cases(root).items():
        field=next(item for item in FIELD if item[0]==name)
        _,rate,cam,num,_=field
        original=next(x for x in read(root/f"{rate}fps_causal.json")["tracks"][cam] if x["id"]==num)
        old={round(t,1):box for t,box in original["path"]}
        last,empty=FIELD_WINDOWS[name]
        known={}
        archived=[]
        for i,(t,detections,_) in enumerate(clip.frames):
            box=old.get(t)
            j=closest(box,detections) if box is not None else None
            archived.append(j if i>max(seeds) else None)
            if i<=max(seeds):
                continue
            if t<=last and j is not None:
                known[i]=j
            elif t>=empty:
                known[i]=None
        yield clip,seeds,known,archived


def score(clip,links,known,available=None):
    sizes={"correct":0,"wrong":0,"missed":0,"right_hold":0,"opportunities":0,
           "identity_errors":0,"recoveries":0,"recovery_opportunities":0}
    last_role="correct"
    missed_run=0
    pending=False
    for i,actual in sorted(known.items()):
        picked=links[i]
        if actual is not None:
            sizes["opportunities"]+=1
            if pending:
                if picked==actual:
                    sizes["recoveries"]+=1
                    pending=False
                elif picked is not None:
                    pending=False
            missed_run=0
        elif available is not None and not available[i]:
            missed_run+=1
            if missed_run==1:
                # An absent subject followed by an observed subject admits recovery.
                recoverable=any(x is not None for j,x in known.items() if j>i)
                if recoverable:
                    sizes["recovery_opportunities"]+=1
                    pending=True
        if picked is None:
            sizes["missed" if actual is not None else "right_hold"]+=1
            continue
        if picked==actual:
            sizes["correct"]+=1
            last_role="correct"
        else:
            sizes["wrong"]+=1
            if last_role!="wrong":
                sizes["identity_errors"]+=1
            last_role="wrong"
    return sizes


def totals(rows):
    if not rows:
        return {"targets":0}
    sums={key:sum(r["counts"][key] for r in rows) for key in rows[0]["counts"]}
    total=sums["correct"]+sums["wrong"]
    return {**sums,"targets":len(rows),"picks_precision":sums["correct"]/total if total else None,
            "visible_detection_retention":sums["correct"]/sums["opportunities"] if sums["opportunities"] else None,
            "cases_with_wrong_links":sum(r["counts"]["wrong"]>0 for r in rows),
            "elapsed_s":sum(r["elapsed_s"] for r in rows)}


def measure(group,scene,clip,seeds,known,detailed,visibility=None,archived=None):
    methods=VARIANTS+("archived_original",) if archived is not None else VARIANTS
    for method in methods:
        started=perf_counter()
        links,audit=(archived,{}) if method=="archived_original" else run_target(clip,seeds,method)
        detailed.append({"group":group,"scene":scene,"clip":clip.name,"algorithm":method,
            "counts":score(clip,links,known,visibility),"elapsed_s":perf_counter()-started,
            "times":[t for t,_,_ in clip.frames],"links":links,"known":known,"diagnostics":audit})


def run(archive,public_data,weights,out,metrics):
    cv.setNumThreads(1)
    out.mkdir(exist_ok=True,parents=True)
    detailed=[]
    for clip,seeds,known,archived in field_targets(archive):
        measure("field","known_switch",clip,seeds,known,detailed,archived=archived)
    for scene,(clip,seeds,all_labels,visible) in cases():
        known={i:row.get(0) for i,row in enumerate(all_labels) if i>max(seeds)}
        measure("synthetic",scene,clip,seeds,known,detailed,visible)
    for kind in ("native","degraded"):
        for clip in public_clips(public_data,weights,kind):
            for seeds,identity,mapped in public_targets(clip):
                known={}
                for i in range(max(seeds)+1,len(clip.frames)):
                    reference=clip.known[i]
                    # Unmatched frames with an annotated target are detector misses,
                    # not a clean test of association; keep them out of link scoring.
                    if identity in reference and identity not in mapped[i]:
                        continue
                    known[i]=mapped[i].get(identity)
                measure(f"KITTI_{kind}",clip.name,clip,seeds,known,detailed)
    (out/"details-local.json").write_text(json.dumps(detailed,indent=2),encoding="utf-8")
    groups=defaultdict(list)
    subgroups=defaultdict(list)
    for row in detailed:
        groups[row["group"],row["algorithm"]].append(row)
        if row["group"] in {"field","synthetic"}:
            subgroups[row["group"],row["clip"] if row["group"]=="field" else row["scene"],row["algorithm"]].append(row)
    report={}
    for (group,method),rows in groups.items():
        report.setdefault(group,{})[method]=totals(rows)
    samples={}
    for (group,scene,method),rows in subgroups.items():
        samples.setdefault(group,{}).setdefault(scene,{})[method]=totals(rows)
    metrics.write_text(json.dumps({"groups":report,"breakdown":samples,"labels":
        {"field":"Work-checked snapshots; ambiguous intervals omitted","synthetic":"generated target ID",
         "KITTI":"cached official tracking label subset; one seed target per episode"},
        "observations":{"association_max_gap_s":2.5,"kitti_interval_s":.6,"kitti_size":[864,486],
          "synthetic_n":64,"scope":"association only","field_detector_sha256":
           read(archive/"capture.json")["weights_sha256"]},
        "field_archive_sha256":hashlib.sha256((archive/"replay-sealed.json").read_bytes()).hexdigest(),
        "no_parking_count_data_read":True},indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","public_data","weights","out","metrics"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
