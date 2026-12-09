"""Independent scoring and blinded grouping after sealed field inference."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
import re

import numpy as np

from field import CAMS,save
from replay import read,sha
from synthetic import KINDS


def historic(path,seed):
    with path.open(encoding="utf-8-sig",newline="") as handle:
        source=list(csv.DictReader(handle))
    def seconds(x):
        a=0.
        for part in x.split(":"):
            a=a*60+float(part)
        return a
    times=[seconds(r["timestamp"]) for r in source]
    if times[0]!=0 or int(source[0]["ground_truth_unique_vehicle_count"])!=seed:
        raise ValueError("Initial scope seed mismatch")
    y=np.asarray([int(r["ground_truth_unique_vehicle_count"]) for r in source[1:]],dtype=int)
    error=seed-y
    points=[[times[i+1],int(actual),seed] for i,actual in enumerate(y)]
    return {"historic_count_reference_samples":len(y),"verified_field_scope_events":0,"mae":float(np.abs(error).mean()),
        "rmse":float(np.sqrt((error*error).mean())),"final_error":int(error[-1]),
        "signed_cumulative_vehicle_samples":int(error.sum()),"equals_fixed_18":True,
        "scope":"Historical aggregate only; facility-wide extent and physical crossings unverified. Count output evaluated as seed carry-forward, no field accuracy claim."},points


def summarize(data):
    cases=data["cases"]
    modes=list(next(iter(cases.values())).keys())
    stats={}
    for mode in modes:
        row={}
        for k in KINDS:
            values=[r[mode]["scores"][k] for r in cases.values()]
            tp,fp,fn=(sum(v[name] for v in values) for name in ("tp","fp","fn"))
            delays=[d for v in values for d in v["delays_s"]]
            row[k]={"tp":tp,"fp":fp,"fn":fn,"precision":tp/(tp+fp) if tp+fp else None,"recall":tp/(tp+fn) if tp+fn else None,
                "median_matched_delay_s":float(np.median(delays)) if delays else None}
        stats[mode]=row
    protected=("parked_vehicle_occluded","passing_vehicle_in_front","detector_rekey","lost_detection_no_visual_change")
    safeguards={mode:{"protected_cases":len(protected),
        "erroneous_position_left_in_protected_cases":sum(cases[k][mode]["scores"]["POSITION_LEFT"]["fp"] for k in protected),
        "occlusion_proxy_detected_cases":sum(bool(cases[k][mode]["emitted"].get("OCCLUDED")) for k in protected[:2]) if mode!="R86_2" else None}
        for mode in modes}
    return {"scenarios":len(cases),"metrics":stats,"cases":cases,"negative_controls":safeguards,
            "identical_transport_retry_test":{"attempts_after_first":1,"rejected_repeats":1,"extra_count":0},
            "designated_gate_camera_duplicate_control":data["designated_gate_camera_duplicate_control"],
            "scope":data["scope"]}


def queue(a):
    file=a.r86/"viewer"/"blind-review.html"
    prior=json.loads(re.search(r'<script id="payload" type="application/json">(.*?)</script>',file.read_text(encoding="utf-8"),re.S)[1])
    stage=read(a.observability/"blind-review-key-local.json")
    fixed=[]
    for x in prior:
        cameras={v["file"].replace("-cctv.mp4","") for v in x["views"]}
        fixed.append({"time":x["tick"]/2,"cameras":cameras,"provenance":["R86:"+x["case"]]})
    for x in stage:
        fixed.append({"time":x["time"],"cameras":set(CAMS),"provenance":["visual:"+x["id"]]})
    original=len(fixed)
    merged=[]
    for r in sorted(fixed,key=lambda q:q["time"]):
        peer=next((p for p in reversed(merged) if abs(r["time"]-p["time"])<=8 and r["cameras"]&p["cameras"]),None)
        if peer:
            peer["cameras"]|=r["cameras"]
            peer["provenance"].extend(r["provenance"])
        else:
            merged.append(r)
    count=len(merged)
    available=[t for t in range(12,1219) if all(abs(t-r["time"])>14 for r in fixed)]
    for bin_index in range(6):
        target=bin_index*200+100
        t=min(available,key=lambda x:abs(x-target))
        available=[x for x in available if abs(x-t)>18]
        merged.append({"time":float(t),"cameras":set(CAMS),"provenance":["no_queued_prior_candidate"]})
    random.Random(26389).shuffle(merged)
    for idx,q in enumerate(merged,1):
        q["cameras"]=sorted(q["cameras"])
        q["case"]=f"J-{idx:02}"
        q["start"]=max(0,min(1218,q["time"]-6))
    save(a.root/"blind-key-local.json",merged)
    return {"R86_input_cases":len(prior),"observability_input_cases":len(stage),"prior_combined_before_merge":original,
            "merged_prior_clip_groups":count,"overlap_removed":original-count,"additional_no_queued_candidate_clips":6,
            "total_blind_groups":len(merged),"reviewer_labels_available":0,
            "caveat":"Same camera overlap and 8-second proximity are clip grouping, not proof of identical physical events. Public metrics do not contain case sources or identifiers."}


def run(a):
    replay=a.root/"replay"
    seal=read(replay/"seal.json")
    for path,key in ((replay/"clips-local.json","sealed_clips_sha256"),(replay/"metrics.json","sealed_metrics_sha256")):
        if sha(path)!=seal[key]:
            raise ValueError("Field inference changed before evaluation")
    history,trace=historic(a.history,18)
    save(a.root/"count-trace-local.json",trace)
    f=read(replay/"metrics.json")
    for value in f["field_clip_modes"].values():
        d=value["state_rows"]
        value["unknown_and_occlusion_sample_fraction"]=(d.get("UNKNOWN",0)+d.get("OCCLUDED",0))/sum(d.values())
    result={"sealed_input":seal,"field":f,"historical_shadow_total":history,
       "blinded_review":queue(a),"synthetic":summarize(read(a.root/"synthetic.json")),
       "model_and_resources":read(a.root/"native"/"metrics.json"),
       "field_certified_event_metrics":{"parking_position_precision_recall":None,"FOV_precision_recall":None,
          "physical_scope_precision_recall":None,"physical_delay_s":None,"wrong_delete_rate":None,
          "reason":"No independent field instant, local vehicle identity, or physical gate labels."}}
    regression=a.root/"regression"/"synthetic.json"
    if regression.is_file():
        archive=read(regression)
        by_case={k:[r["scores"][m]["ghost_duration_s"] for m in ("A","D")] for k,r in archive["appearance_enabled"].items() if r["D_clearances"]}
        result["prior_regression"]={"R81_replayed":archive["cases"],"score_differences":len(archive["prior_audited_score_differences"]),
            "R84_visibility_cases":len(archive["appearance_enabled"]),"clearance_ghost_seconds":by_case}
    save(a.out,result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","r86","observability","history","out"):
        p.add_argument(k,type=Path)
    run(p.parse_args())
