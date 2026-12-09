"""Compare sealed counts on the shared 10-second grid without fitting labels."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from native import CAMS,TIMES
sys.path.append(str(Path(__file__).resolve().parent.parent/"study-direct-count"))
from score import read_sealed,score,save


def load(path):
    return json.loads(path.read_bytes())


def seeded(series,seed):
    return [seed+n-series[0] for n in series]


def row_check(rows):
    if [r["time_s"] for r in rows]!=list(TIMES):
        raise ValueError("Expected the complete 10-second grid")


def audited_previous(rows):
    flags=Counter()
    for r in rows:
        flags.update(k for k,present in r["visually_supported_overlap_hypotheses"].items() if present)
    evidence_fields=("objects","parts","vehicle_boxes","object_id","source_frame_by_vehicle")
    return {"rows":len(rows),"camera_entries":sum(len(r["panels"]) for r in rows),
            "vehicle_level_fields_present":any(any(key in panel for key in evidence_fields)
                for r in rows for panel in r["panels"].values()),
            "previous_pairs_counted_by_hypothesis":dict(flags),
            "records_with_current_vs_held_pair_provenance":0}


def run(previous,visual,auto,archive,history,timing,public,local,seed):
    old=read_sealed(previous)
    person=load(visual)
    models=load(auto)
    row_check(person["rows"])
    row_check(models["rows"])
    digest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (previous,visual,auto)}
    anchor_families={"sedan_reverse":"dark_reversing_sedan",
                     "sedan_advance_adjust":"dark_reversing_sedan",
                     "sedan_return_adjust":"dark_reversing_sedan",
                     "suv_pass_side_front":"silver_suv",
                     "silver_sedan_turn":"silver_sedan",
                     "silver_sedan_reverse":"silver_sedan"}
    fresh_by_family=Counter()
    for old_row, new_row in zip(old,person["rows"],strict=True):
        for label in new_row["current_overlap_candidates"]:
            key=anchor_families[label]
            if old_row["visually_supported_overlap_hypotheses"].get(key):
                fresh_by_family[key]+=1
    old_audit=audited_previous(old)
    old_audit["also_seen_in_new_current_or_prior_only_review"]=dict(fresh_by_family)
    old_audit["old_pair_instances_without_new_anchor_review"]=sum(
        count-fresh_by_family[key] for key,count in old_audit["previous_pairs_counted_by_hypothesis"].items())
    archive_a={}
    for cam in CAMS:
        counts={}
        with (archive/f"{cam}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                d=json.loads(line)
                if d["frame"]%20==0:
                    counts[d["frame"]//2]=len(d["direct"])
        archive_a[cam]=[counts[t] for t in TIMES]

    # Historical reference is opened after all visual and automatic predictions
    # are materialized. It is not passed into any inference entry point.
    with history.open(encoding="utf-8-sig",newline="") as f:
        truth=list(csv.DictReader(f))
    if [60*int(r["timestamp"].split(":")[0])+int(r["timestamp"].split(":")[1]) for r in truth]!=list(TIMES):
        raise ValueError("Unexpected historical times")
    unique=[int(r["ground_truth_unique_vehicle_count"]) for r in truth]
    methods=list(models["rows"][0]["cameras"][CAMS[0]]["counts"])
    panel_arrays={}
    panel_metrics={}
    for slot,cam in enumerate(CAMS,1):
        target=[int(r[f"cctv{slot}_count"]) for r in truth]
        current=[r["cameras"][cam]["current"] for r in person["rows"]]
        previous_window=[r["cameras"][cam]["past"] for r in person["rows"]]
        panel_arrays[cam]={"archive_direct":archive_a[cam],
                           "work_current_frame":current,"work_selective_past":previous_window}
        panel_arrays[cam].update({k:[r["cameras"][cam]["counts"][k] for r in models["rows"]] for k in methods})
        panel_metrics[cam]={}
        for name,result in panel_arrays[cam].items():
            if any(x is None for x in result):
                panel_metrics[cam][name]={"reviewed_n":sum(x is not None for x in result),
                                         "all_sample_score":None}
                continue
            panel_metrics[cam][name]={
                "absolute":score(target,result),
                "relative":score(seeded(target,0),seeded(result,0),skip_first=True),
            }
    unique_methods={
        "fixed_18":[seed]*len(TIMES),
        "previous_work_offline":seeded([r["aggregate"]["visible_unique_point_assuming_remaining_unmatched_are_distinct"]
                                      for r in old],seed),
        "previous_work_raw_panel_sum":seeded([r["aggregate"]["panel_visible_sum"] for r in old],seed),
    }
    for name in panel_arrays[CAMS[0]]:
        columns=[panel_arrays[cam][name] for cam in CAMS]
        if any(x is None for col in columns for x in col):
            continue
        totals=[sum(values) for values in zip(*columns)]
        unique_methods[f"{name}_sum"]=seeded(totals,seed)
        if name=="past_partial":
            current_matches=[len(r["current_match_candidates"]) for r in models["rows"]]
            unique_methods["automatic_current_evidence_dedup"]=seeded(
                [n-m for n,m in zip(totals,current_matches,strict=True)],seed)
        if name=="work_selective_past":
            current_work=[len(r.get("current_overlap_candidates",[])) for r in person["rows"]]
            unique_methods["work_current_evidence_dedup"]=seeded(
                [n-m for n,m in zip(totals,current_work,strict=True)],seed)
    reference_targets={cam:[int(x[f"cctv{i}_count"]) for x in truth] for i,cam in enumerate(CAMS,1)}
    partial_totals={m:sum(r["cameras"][cam]["counts"][m] for r in models["rows"] for cam in CAMS) for m in methods}
    motion=Counter(r["motion"] for t in models["rows"] for cam in CAMS for r in t["cameras"][cam]["motion_boxes"])
    source=load(timing)
    source.pop("requested_to_pts")
    public.mkdir(parents=True,exist_ok=True)
    metrics={
        "seals_sha256":digest,"old_work_audit":old_audit,"source":source,
        "new_visual_review":{"direct_panel_samples":sum(r["cameras"][cam]["current"] is not None for r in person["rows"] for cam in CAMS),
            "past_panel_samples_explicitly_reviewed":sum(r["cameras"][cam]["past_reviewed"] for r in person["rows"] for cam in CAMS),
            "vehicle_level_case_records":len(person["object_cases"]),
            "cross_view_candidate_events":sum(len(r.get("current_overlap_candidates",[])) for r in person["rows"]),
            "session":person["protocol"]},
        "automatic_execution":models["execution"],"automatic_settings":models["settings"],
        "automatic_current_pair_candidates":sum(len(r["current_match_candidates"]) for r in models["rows"]),
        "automatic_total_detections_by_arm":partial_totals,"automatic_motion_labels":dict(motion),
        "panel_metrics":panel_metrics,"seeded_history_metrics":{
            name:score(unique,result,skip_first=True) for name,result in unique_methods.items()},
        "physical_scope_verified":False,
    }
    save(public/"metrics.json",metrics)
    save(local/"series-local.json",{"times":list(TIMES),"unique_truth":unique,"unique_estimates":unique_methods,
        "panel_truth":reference_targets,"panel_estimates":panel_arrays})
    return metrics


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("previous","visual","auto","archive","history","timing","public","local"):
        p.add_argument(name,type=Path)
    p.add_argument("--seed",type=int,required=True)
    run(**vars(p.parse_args()))
