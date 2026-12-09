"""Use archived human labels only after the frozen detection and event replays are sealed."""
import argparse
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import sqlite3

import numpy as np

from capture import save,sha

CAMS=("top_left","bottom_left","bottom_right")
FIELDS=("cctv1_count","cctv2_count","cctv3_count")


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def table(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def tenth(s):
    v=0.
    for part in s.split(":"):
        v=v*60+float(part)
    return round(v*10)


def fraction(k,n):
    return float(k/n) if n else None


def counts(y,p):
    y,p=np.array(y,dtype=int),np.array(p,dtype=int)
    e=p[1:]-y[1:]
    yd=np.diff(y)
    pd=np.diff(p)
    altered=yd!=0
    matched=np.sign(yd)==np.sign(pd)
    tp=(altered&matched)
    up=yd>0
    down=yd<0
    return {"scored_timestamps":len(e),"mae":float(np.abs(e).mean()),"rmse":float(np.sqrt(np.mean(e**2))),
        "exact_count_fraction":float(np.mean(e==0)),"max_absolute_count_error":int(np.abs(e).max()),
        "changed_intervals":int(altered.sum()),"steady_intervals":int((~altered).sum()),
        "direction_correct_on_changed":int(tp.sum()),"direction_accuracy_on_changed":fraction(tp.sum(),altered.sum()),
        "direction_correct_increases":int((up&matched).sum()),"increases":int(up.sum()),
        "direction_correct_decreases":int((down&matched).sum()),"decreases":int(down.sum()),
        "exact_magnitude_and_direction_on_changed":int((altered&(yd==pd)).sum()),
        "exact_delta_fraction_all":float(np.mean(yd==pd)),
        "proposed_nonzero_intervals":int((pd!=0).sum()),
        "signed_precision_per_proposal":fraction(tp.sum(),(pd!=0).sum()),
        "false_net_changes_on_steady":int((~altered&(pd!=0)).sum()),
        "false_change_rate_on_steady":fraction((~altered&(pd!=0)).sum(),(~altered).sum()),
        "cumulative_signed_count_error":int(e.sum()),"final_error":int(e[-1])}


def local_labels(a,source_sha):
    base=a.archive
    review=base/"new_local_validation_55_02"
    direct=table(review/"ALL_35_LOCAL_TIME_GT_EVALUATION.csv")
    republished=table(base/"occlusion_ownership_75_01"/"evaluation"/"EXACT_35_COMPARISON.csv")
    def key(x):
        return (x["local"],int(x["frame"]),round(float(x["PTS"]),6))
    wanted=defaultdict(set)
    provenance={k:Counter() for k in ("negative_human","v2_human")}
    summary={"research55_direct_occupancy_rows":len(direct),"research75_rows":len(republished),
       "research75_same_local_frame_pts_as_55":len({key(x) for x in direct}&{key(x) for x in republished}),
       "research55_occupancy_distribution":Counter(x["human_occupancy"] for x in direct)}
    for row in direct:
        wanted[key(row)].add(row["human_occupancy"])
    for name,folder in (("negative_human","verified_negative_gt_01"),("v2_human","v2_policy_verified_01")):
        rows=read(base/folder/"VERIFIED_FINAL_ANSWERS.json")
        stat=provenance[name]
        for row in rows:
            field=row["field"]
            stat["rows"]+=1
            stat[field]+=1
            if row.get("exact_transition_time_verified") is True and field.endswith("_event"):
                stat["exact_physical_event_time"]+=1
            if field!="occupancy" or row.get("comparison_mode")!="SAME_FRAME":
                continue
            local=row.get("local_slot_id")
            frame=row.get("answer_frame",row["current"].get("frame"))
            pts=row.get("answer_PTS",row["current"].get("pts"))
            if row.get("video_sha256")!=source_sha or local is None or frame is None or pts is None:
                stat["occupancy_harmonization_unavailable"]+=1
                continue
            status=str(row["value"]).strip().upper()
            if status not in ("OCCUPIED","EMPTY","NOT_VISIBLE","UNKNOWN"):
                stat["occupancy_label_definition_unavailable"]+=1
                continue
            wanted[(str(local),int(frame),round(float(pts),6))].add(status)
            stat["eligible_exact_occupancy_rows"]+=1
    summary["late_direct_sources"]=provenance
    summary["historical_context_review_rows"]=len(read(base/"human_event_reviews_01.json")["reviews"])
    summary["track7_context_review_present"]=bool(read(base/"track7_human_review_20261029.json").get("review"))
    with sqlite3.connect((review/"DIRECT_REVIEW_READ_ONLY_SNAPSHOT.sqlite3").as_uri()+"?mode=ro",uri=True) as db:
        summary["direct_review_database_rows_by_table"]={name:db.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
            for name in ("field_meta","field_history")}
    for tag,rel in {"core_replay":"new_local_validation_55_02/CORE_EIGHT_SLOT_REGRESSION.csv",
        "legacy_reliability":"eight_slot_reliability_01/EXISTING_STATE_GT_EVALUATION.csv",
        "multi_policy_regression":"realtime_event_01/FROZEN_SLOT_GT_REGRESSION.csv",
        "owner_simplification":"owner_policy_simplification_01/THIRTEEN_OCCUPANCY_GT_EVALUATION.csv"}.items():
        subset=table(base/rel)
        summary[tag]={"rows":len(subset),"scope_provenance_counts":Counter(x.get("truth_scope") or x.get("provenance") or x.get("group") or "unspecified" for x in subset),
            "pooled_as_new_independent_truth":False}
    observations={}
    for p in lines(a.r76/"inference"/"predictions.jsonl"):
        k=(p["local"],int(p["frame"]),round(float(p["pts"]),6))
        if k in wanted:
            observations[k]=p
    confusion=Counter()
    no_match=conflicts=supported=correct=direct_supported=direct_matches=0
    direct_keys={key(x) for x in direct}
    for k,values in wanted.items():
        if len(values)>1:
            conflicts+=1
            continue
        p=observations.get(k)
        if p is None:
            no_match+=1
            continue
        pred=p["state"]
        y=next(iter(values))
        active=p["supported"]
        confusion[f"{'supported' if active else 'unsupported'}|{y}|{pred}"]+=1
        direct_matches+=k in direct_keys
        direct_supported+=active and k in direct_keys
        supported+=active and y in ("EMPTY","OCCUPIED")
        correct+=active and y in ("EMPTY","OCCUPIED") and pred==y
    summary["exact_occupancy_scope"]={"combined_unique_keys":len(wanted),"missing_exact_match":no_match,"conflicting_labels":conflicts,
        "direct_55_matched":direct_matches,"direct_55_operationally_supported_in_archive":direct_supported,
        "operationally_supported_with_empty_occupied_truth":supported,
        "correct_among_supported_binary_truth":correct,"strict_fraction_including_abstentions":fraction(correct,supported),
        "confusion":confusion,"scope":"Registered legacy LOCAL slot predictions at exact original frame and PTS, only on verified ground truth key. No comparison to panel counts."}
    summary["certified_individual_crossing_events_for_historical_count_timeline"]=None
    return summary


def run(a):
    seal=read(a.causal/"seal.json")
    if sha(a.native/"detect.jsonl")!=seal["detector_sha256"]:
        raise ValueError("Frozen detections changed after inference")
    arms={}
    for name,digest in seal["trials_sha256"].items():
        file=a.causal/name
        if sha(file)!=digest:
            raise ValueError("Frozen replay changed before scoring")
        arms[file.stem]=read(file)
    # The first read of human count values is below the detector and replay verification.
    source=table(a.history)
    if len(source)!=124 or any(tenth(x["timestamp"])!=i*100 for i,x in enumerate(source)):
        raise ValueError("Expected 124 historical samples on the legacy assessment grid")
    unique=[int(r["ground_truth_unique_vehicle_count"]) for r in source]
    occupied=[int(r["ground_truth_occupied_space_count"]) for r in source]
    if unique[0]!=seal["seed"] or unique[0]!=18:
        raise ValueError("Initial externally provided value differs from the historical index row")
    truth_panel=[[int(r[k]) for r in source] for k in FIELDS]
    a84=[read(a.r84/"replay"/cam/"count-stream.json") for cam in CAMS]
    a86=[{r["tick"]:r for r in lines(a.r86/"event-replay"/f"{cam}.jsonl") if not r["tick"]%20} for cam in CAMS]
    native0=next(lines(a.native/"detect.jsonl"))
    reference=next(iter(arms.values()))["windows"]
    shared_panel=np.array([[len(r) for r in native0["observations"]]]+[r["direct_per_camera"] for r in reference],dtype=int).T.tolist()
    for arm in arms.values():
        current=[q["direct_per_camera"] for q in arm["windows"]]
        if current!=[r["direct_per_camera"] for r in reference]:
            raise ValueError("Cadence comparison endpoint detections lost parity")
    panel={
        "R84_direct":[[d[str(20*i)]["direct"] for i in range(124)] for d in a84],
        "R84_E_observed":[[d[str(20*i)]["methods"]["E_map_display_only"][0] for i in range(124)] for d in a84],
        "R84_E_confirmed_plus_estimated":[[sum(d[str(20*i)]["methods"]["E_map_display_only"]) for i in range(124)] for d in a84],
        "R86_direct":[[d[20*i]["counts"]["A_direct"] for i in range(124)] for d in a86],
        "R86_event_observed":[[len(d[20*i]["events"]["observed"]) for i in range(124)] for d in a86],
        "R86_event_confirmed_plus_estimated":[[d[20*i]["counts"]["E_event"] for i in range(124)] for d in a86],
        "new_shared_direct_detector":shared_panel}
    panel_scores={}
    for name,d in panel.items():
        panel_scores[name]={cam:counts(y,p) for cam,y,p in zip(CAMS,truth_panel,d,strict=True)}
    global_scores={"fixed_18":counts(unique,[18]*len(unique))}
    paired_global={"fixed_18":counts(unique[3:],[18]*(len(unique)-3))}
    scores_arms={}
    for key,r in arms.items():
        windows=r["windows"]
        labels=[18]+[w["count"] for w in windows]
        global_scores[key]=counts(unique,labels)
        paired_global[key]=counts(unique[3:],labels[3:])
        unknown=r["sampled_states"].get("UNKNOWN",0)+r["sampled_states"].get("OCCLUDED",0)
        u={k:v for k,v in r.items() if k!="windows"}
        u["unknown_or_occluded_fraction"]=fraction(unknown,sum(r["sampled_states"].values()))
        u["diagnostic_local_event_count_without_preroll_boundary"]={
            label:sum(w["local_event_diagnostics"][j]["emitted"].get(label,0) for w in windows[3:] for j in range(3))
            for label in ("FOV_EXIT","POSITION_LEFT","DEPARTURE_CANDIDATE","PARKED")}
        scores_arms[key]=u
    delta=np.diff(unique).tolist()
    changed=[]
    for j,d in enumerate(delta,1):
        if not d:
            continue
        row={"interval_end_elapsed_seconds":j*10,"historical_net_delta":d,
             "historical_per_camera_net_delta":[r[j]-r[j-1] for r in truth_panel],
             "observed_per_camera_delta":{k:[q[j]-q[j-1] for q in value] for k,value in panel.items()},
             "physical_model_net_delta":0,
             "new_local_diagnostics":{k:{"position_left":sum(w["emitted"].get("POSITION_LEFT",0) for w in v["windows"][j-1]["local_event_diagnostics"]),
                   "screen_exit":sum(w["emitted"].get("FOV_EXIT",0) for w in v["windows"][j-1]["local_event_diagnostics"]),
                   "observed_park_arrivals":sum(w["observed_park_arrivals"] for w in v["windows"][j-1]["local_event_diagnostics"])} for k,v in arms.items()}}
        changed.append(row)
    native=read(a.native/"metrics.json")
    source_sha=read(a.r82/"frames"/"manifest.json")["source_sha256"]
    result={"human_aggregate":{"total_rows":len(source),"assessment_rows":len(source)-1,"initial_seed":unique[0],
        "initial_occupied":occupied[0],"initial_panel_counts":[row[0] for row in truth_panel],
        "changed_intervals":len(changed),"increase_intervals":sum(d>0 for d in delta),"decrease_intervals":sum(d<0 for d in delta),
        "unique_equals_occupied_after_seed":sum(q==p for q,p in zip(unique[1:],occupied[1:],strict=True)),
        "whole_vehicle_scope_verified":False,
        "individual_simultaneous_events_can_exist_in_steady_intervals":True},
        "physical_gate_counter_against_historical_proxy":global_scores, "same_120_intervals_full_warm_preroll":paired_global,
        "camera_scope":panel_scores,"historical_scope_warnings":{"R76":"Configured slot states only; full lot and camera panels have no comparable output.",
           "R84_R86":"Same sampling and historical panel count units for direct/retained camera diagnostics. Exact legacy census boundary is undocumented. Summed counts are not shared physical totals.",
           "new":"Endpoint masks count observed camera vehicles, not a new physical inventory. High cadence and preroll affect event support but not common endpoint pixels."},
        "shared_replay":scores_arms,"detector":native,"sealed_trials":seal,
        "historical_change_spans":changed,"human_slot_annotation_audit":local_labels(a,source_sha),
        "site_event_precision":None,"site_event_recall":None,"site_event_delay":None,
        "new_person_reviews_required":False}
    save(a.out,result)
    save(a.causal/"plot-ready.json",{"seconds":[i*10 for i in range(124)],"historical_unique":unique,
         "historical_panels":truth_panel,"panel_count_calculation":panel,
         "count_from_gate":arms["10Hz-warm"]["windows"][0]["count"]})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("native","causal","history","archive","r82","r84","r86","r76","out"):
        parser.add_argument(k,type=Path)
    run(parser.parse_args())
