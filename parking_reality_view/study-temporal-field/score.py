"""Read historical counts and archived Work decisions only after the inference seal."""
import argparse
from collections import Counter
import csv
from pathlib import Path
from statistics import mean,median

from run_field import CAMS,read,save,digest


def stats(got,truth,start=1):
    err=[a-b for a,b in zip(got[start:],truth[start:],strict=True)]
    deltas=[(got[i]-got[i-1],truth[i]-truth[i-1]) for i in range(start,len(got))]
    return {"samples":len(err),"mae":mean(map(abs,err)),"rmse":mean(x*x for x in err)**.5,
            "exact":err.count(0),"within_one":sum(abs(x)<=1 for x in err),
            "exact_fraction":err.count(0)/len(err),"within_one_fraction":sum(abs(x)<=1 for x in err)/len(err),
            "increase_hit":sum(a>0 and b>0 for a,b in deltas),"increase_reference":sum(b>0 for _,b in deltas),
            "decrease_hit":sum(a<0 and b<0 for a,b in deltas),"decrease_reference":sum(b<0 for _,b in deltas),
            "exact_change":sum(a!=0 and a==b for a,b in deltas),
            "incorrect_changes":sum(a!=0 and a!=b for a,b in deltas),
            "false_changes_in_unchanged_intervals":sum(a!=0 and b==0 for a,b in deltas),
            "absolute_cumulative_error":sum(map(abs,err)),"signed_cumulative_error":sum(err),
            "max_abs_error":max(map(abs,err)),"last_error":err[-1],
            "mae_by_three_periods":[mean(abs(v) for v in err[a:b]) for a,b in
                 [(0,len(err)//3),(len(err)//3,2*len(err)//3),(2*len(err)//3,len(err))]]}


def aligned_truth(history,times):
    with history.open(encoding="utf-8-sig",newline="") as file:
        rows=list(csv.DictReader(file))
    if [60*int(m)+int(s) for row in rows for m,s in [row["timestamp"].split(":")]]!=times:
        raise ValueError("History does not represent the exact 124 time points")
    labels={"unique":"ground_truth_unique_vehicle_count","occupied":"ground_truth_occupied_space_count",
            **{cam:f"cctv{i}_count" for i,cam in enumerate(CAMS,1)}}
    return {k:[int(row[col]) for row in rows] for k,col in labels.items()}


def archived(fps,times,data):
    run=read(data/"aisle"/f"{fps}fps_fixed_map_retrospective.json")
    return [18+sum(r["delta"] for r in run["events"] if r["decision_s"]<=t) for t in times]


def review_records(data):
    source=read(data/"simultaneous-review"/"work-three-view-sealed.json")
    return source["records"]


def audit_work(traces,reference):
    # Development time windows only; never represent known cross-camera identities.
    cams={"M02":("top_left","bottom_left"),"M03":("top_left","bottom_left"),
          "M04":("bottom_left","top_left"),"M10":("bottom_right","bottom_left"),
          "M15":("bottom_right","bottom_left")}
    rows=[]
    for r in reference:
        if r["continuity"]!="extension":
            continue
        a,b=cams[r["id"]]
        first,last=r["witness"]
        left=[x["id"] for x in traces if x["camera"]==a and
              x["first_s"]<=first and x["last_s"]>=r["first_s"]]
        right=[x["id"] for x in traces if x["camera"]==b and
               x["first_s"]<=last and x["last_s"]>=first]
        rows.append((left,right))
    return {"windows":len(rows),"source_window_has_motion":sum(bool(a) for a,_ in rows),
            "destination_window_has_motion":sum(bool(b) for _,b in rows),
            "both_windows_have_motion":sum(bool(a and b) for a,b in rows),
            "all_archived_motion_cases":len(reference),
            "archived_explicit_witness_windows":sum(bool(r["witness"]) for r in reference),
            "archived_witness_windows_with_any_local_graph_segment":sum(
                any(x["first_s"]<=r["witness"][-1] and x["last_s"]>=r["witness"][0] for x in traces)
                for r in reference if r["witness"]),
            "archived_terminal_categories":dict(Counter(r["terminal"] for r in reference))}


def run(inference,history,local,output,stability=None):
    seal=read(inference.with_name("inference-seal.json"))
    if seal["sha256"]!=digest(inference) or inference.name!=seal["inference_file"]:
        raise ValueError("Inference JSON digest did not match")
    source=read(inference)
    times=source["times"]
    stable=None
    if stability is not None:
        stable=read(stability)
        if (read(stability.with_name("stability-seal.json"))["sha256"]!=digest(stability) or
            stable["base_seal"]!=seal["sha256"] or stable["times"]!=times):
            raise ValueError("Count stability output does not match the frozen inference")
    true=aligned_truth(history,times)
    if true["unique"][0]!=18:
        raise ValueError("Historical first count differs from frozen initial condition")
    work=read(local/"causal-provisional-full"/"scored-details-local.json")
    previous=read(local/"causal-auto"/"2fps"/"score-series-local.json")
    if work["times"]!=times or previous["times"]!=times:
        raise ValueError("Prior counts do not use the same history grid")
    reference=review_records(local)
    gathered={}
    plots={}
    for fps,details in source["fps"].items():
        temporal=details["modes"]["temporal"]
        available={k:[x for x in temporal["seeded_relative"][k]] for k in ("raw","assisted")}
        projections={"fixed_18":[18]*len(times),"prior_aisle":archived(fps,times,local),
                    "prior_work":work["predictions"]["live_provisional"],
                    "absolute_panel_sum":temporal["panel_sum"]["raw"],
                    "absolute_panel_sum_plus_pixel":temporal["panel_sum"]["assisted"],
                    "seed18_relative_raw":available["raw"],"seed18_relative_pixel":available["assisted"]}
        if fps=="2":
            projections["prior_integrated_corrected"]=previous["predicted"]["D_corrected"]
        for mode,entry in details["modes"].items():
            projections[f"graph_events_{mode}"]=entry["seeded_events"]
        extra=stable["fps"][fps] if stable else None
        if extra:
            projections.update(extra["predictions"])
        plots[fps]=projections
        shot={}
        for mode,entry in details["modes"].items():
            fusion=entry["fusion"]
            events=entry["events"]
            shot[mode]={"camera_graphs":entry["cameras"],
                        "route_estimates":dict(Counter("up" if e["delta"]>0 else "down" for e in events)),
                        "median_route_display_delay_s":median([r["time"]-r["observed"] for r in events]) if events else None,
                        "corrections":entry["corrections"],"confirmed_facility_events":entry["confirmed_facility_events"],
                        "fusion":{**fusion,"simultaneous":len(fusion["simultaneous"]),
                                  "sequential":len(fusion["sequential"])} if fusion else None,
                        "work":audit_work(entry["tracks"],reference)}
        approx_range=temporal["detected_identity_range_only"]
        width=[h-l for l,h in zip(*approx_range)]
        gathered[fps]={"throughput":details["environment"],
                       "per_camera":{arm:{k:stats(v,true[k]) for k,v in counts.items()}
                                     for arm,counts in temporal["counts_by_camera"].items()},
                       "raw_sum_initial":temporal["panel_sum"]["raw"][0],
                       "local_pixel_extra_observations":sum(b-a for a,b in zip(
                            temporal["panel_sum"]["raw"],temporal["panel_sum"]["assisted"])),
                       "detected_identity_range_mean_width":mean(width),
                       "count_scores":{key:{name:stats(v,true[name]) for name in ("unique","occupied")} for key,v in projections.items()},
                       "after_360_s":{key:stats(v,true["unique"],37) for key,v in projections.items()},
                       "count_stability":None if not extra else {
                            "settings":stable["settings"],
                            "actual_retractions":0,
                            "conditional_count_changes":len(extra["conditional_changes"]),
                            "median_condition_delay_s":median([e["time"]-e["first_candidate"]
                                for e in extra["conditional_changes"]]) if extra["conditional_changes"] else None},
                       "motion":shot}
    save(output,{"inference_seal":seal["sha256"],"camera_history_map":dict(zip(CAMS,[1,2,3])),
                 "history_sha256":digest(history),"history_samples":len(times),"fps":gathered,
                 "field_identity_accuracy":None,"physical_facility_scope_verified":False})
    save(output.with_name("scored-local-series.json"),{"times":times,"historical":true,"counts":plots})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("inference","history","local","output"):
        cli.add_argument(k,type=Path)
    cli.add_argument("--stability",type=Path)
    run(**vars(cli.parse_args()))
