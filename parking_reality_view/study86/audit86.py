"""Collect common-scope historic scoring and separate configured occupancy evidence."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import re
import json

import numpy as np

from event86 import RULE
from frames82 import VIEWS, save
from observe83 import checksum, load, stream
from score85 import errors


def csv_read(file):
    with file.open(encoding="utf-8-sig",newline="") as handle:
        return list(csv.DictReader(handle))


def tick(v):
    t=0.
    for part in v.split(":"):
        t=t*60+float(part)
    return round(2*t)


def scope(a):
    data=csv_read(a.history)
    held={e["tick"] for e in load(a.r81/"historical"/"historical-points.json")[VIEWS[0]]["historical"]}
    subsets=[r for r in data if tick(r["timestamp"]) in held]
    both=Counter()
    tags=Counter()
    for r in subsets:
        panel=sum(int(r[f"cctv{k}_count"]) for k in (1,2,3))
        unique=int(r["ground_truth_unique_vehicle_count"])
        occupied=int(r["ground_truth_occupied_space_count"])
        both[(panel-unique,unique-occupied)]+=1
        tags.update([r["overlap_cctv"].strip()])
    keys=[x for x in data[0] if "count" in x or "overlap" in x]
    return {"history_sha256":checksum(a.history),"raw_rows":len(data),"matched_historical_rows":len(subsets),
        "columns_relevant":keys,"joint_panel_minus_unique_and_unique_minus_occupied":{f"{x}|{y}":n for (x,y),n in sorted(both.items())},
        "collision_tags_frequency":tags,"physical_instance_ids_in_csv":False,
        "time_bias_is_proven":False,"notes": "Separate manually editable fields in CountGTLabeler. The page does not provide per-vehicle correspondence; author rationale for counts not identified."}


def configured(legacy,annotations):
    seen=Counter()
    state=Counter()
    gold={(r["local"],int(r["frame"])):r for r in csv_read(annotations)}
    matched=Counter()
    supported=set()
    total=set()
    for r in stream(legacy/"inference"/"predictions.jsonl"):
        total.add(r["local"])
        if r["supported"]:
            supported.add(r["local"])
            state[r["state"]]+=1
        else:
            seen[r["state"]]+=1
        ref=gold.get((r["local"],r["frame"]))
        if not ref or abs(r["pts"]-float(ref["PTS"]))>.001:
            continue
        observed=ref["human_occupancy"]
        matched[f"{'supported' if r['supported'] else 'unsupported'}|{observed}|{r['state']}"]+=1
    tel=load(legacy/"inference"/"telemetry.json")
    values=[r["gpu_ms"] for r in tel["frames"] if r["processed"] and r.get("gpu_ms") is not None]
    return {"rows_supported_by_state":state,"rows_unsupported_by_state":seen,
        "configured_local_count":len(total),"supported_locals_emitted":len(supported),"reference_rows":len(gold),
        "exact_original_frame_pts_reference_confusion":matched,"reference_coverage_note":"R55 exact R76 replay development subset. No labelled EMPTY in R55. Accuracy excludes missing rows and abstention coverage must be reported.",
        "gpu_ms_p50_p95_p99":np.quantile(values,[.5,.95,.99]).tolist(),"elapsed_s":tel["elapsed_seconds"],
        "processed_ticks":len(values),"R76_operation_scope":{"supported":8,"unsupported":24,"cross_camera_unverified":11}}


def batch(a):
    refs=load(a.r81/"historical"/"historical-points.json")
    pack={}
    for f in sorted((a.root/"batch").glob("*.json")):
        details=load(f)
        if details["ticks"]!=2461:
            raise ValueError("Incomplete detector replay")
        counts={r["tick"]:r["counts"] for r in stream(f.with_suffix(".jsonl"))}
        details["historical"]={cam:errors([r["truth"] for r in refs[cam]["historical"]],
             [counts[r["tick"]][i] for r in refs[cam]["historical"]]) for i,cam in enumerate(VIEWS)}
        pack[f.stem]=details
    return pack


def event_relations(root):
    kinds={"MOTION_STARTED","PARK_START_CANDIDATE","PARK_COMPLETE_CANDIDATE","PARK_POSITION_LEFT"}
    lists=[[x for x in load(root/"event-replay"/f"{cam}-journal.json")["events"] if x["event"] in kinds] for cam in VIEWS]
    out={}
    for x,y in ((0,1),(0,2),(1,2)):
        counter=sum(u["event"]==v["event"] and abs(u["tick"]-v["tick"])<=4 for u in lists[x] for v in lists[y])
        out[f"{VIEWS[x]}|{VIEWS[y]}"]=counter
    index=defaultdict(list)
    for camera,events in enumerate(lists):
        for event in events:
            index[camera,event["id"]].append(event)
    diagnosed=set()
    scores=[]
    motion_counts=Counter()
    for pair in load(root/"native"/"pairs-local.json"):
        keys=tuple(map(tuple,pair["locals"]))
        if keys in diagnosed:
            continue
        t=pair["tick"]
        a,b=[[(x["event"],x["tick"]) for x in index[key] if abs(t-x["tick"])<=12] for key in keys]
        shared={k for k,ta in a for j,tb in b if k==j and abs(ta-tb)<=4}
        if not shared:
            continue
        diagnosed.add(keys)
        scores.append(pair["native"])
        # Directions belong to distinct unaligned image axes and are recorded only as moving/stationary.
        motion_counts[tuple(v["motion"] for v in pair["observations"])]+=1
    return {"same_type_pairs_within_two_monitor_seconds":out,"accepted_pair_count":0,
            "deduplicated_appearance_pairs_with_local_event_support":len(scores),
            "native_osnet_max_among_event_supported":max(scores,default=None),
            "direction_status_rows":{"|".join(k):v for k,v in motion_counts.items()},
            "basis":"Motion and parking events on the monitor clock; cadence and vehicle correspondence are unknown. No link confirmed."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","history","r81","gold","legacy_archive","public"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    old=configured(a.legacy_archive,a.gold)
    live=a.root/"legacy-replay"
    fresh=configured(live,a.gold) if (live/"inference"/"telemetry.json").is_file() else None
    comparison=None
    if fresh:
        count=Counter()
        x=stream(live/"inference"/"predictions.jsonl")
        y=stream(a.legacy_archive/"inference"/"predictions.jsonl")
        for s,t in zip(x,y,strict=True):
            if any(s[key]!=t[key] for key in ("camera","local","frame","pts")):
                raise ValueError("Historical R76 re-run is not aligned with the archive")
            count["aligned"]+=1
            count["different_state"]+=s["state"]!=t["state"]
            count["different_supported_flag"]+=s["supported"]!=t["supported"]
        comparison=count
    syn=load(a.root/"regression"/"synthetic.json")
    vis={k:[r["scores"][q]["ghost_duration_s"] for q in ("A","D")] for k,r in syn["appearance_enabled"].items() if r["D_clearances"]}
    audit={"history_scope":scope(a),"batch":batch(a),"event_field":load(a.root/"event-replay"/"metrics.json"),
        "event_synthetic":load(a.root/"synthetic-event.json"),"configured_R76_R82_archive":old,"configured_R76_fresh":fresh,"configured_archive_replay_parity":comparison,
        "native_crop_reid":load(a.root/"native"/"metrics.json"),
        "classifier_transfer_to_auto_candidates":load(a.root/"classifier-transfer.json"),"camera_event_correlation":event_relations(a.root),
        "prior_regressions":{"R81_replayed":syn["cases"],"R81_mismatches":len(syn["prior_audited_score_differences"]),
                             "R84_replayed":len(syn["appearance_enabled"]),"visibility_ghost_seconds":vis},
        "delivery":load(a.root/"delivery.json"),"field_instance_truth":None,"physical_ground_truth":None,
        "field_exit_truth":None,"full_parking_lot_count_accuracy":None,"jetson_hardware_run":None}
    frozen_rows=a.legacy_archive.parent/"full-v8m"
    audit["frozen_class_counts"]={cam:Counter(str(v["class"]) for r in stream(frozen_rows/f"{cam}.jsonl") for v in r["direct"]) for cam in VIEWS}
    audit["supported_scope_comparison"]=load(a.root/"common-scope.json")
    audit["viewer_controls"]=load(a.root/"viewer-controls.json")
    audit["clock_pacing"]=load(a.root/"pace.json") if (a.root/"pace.json").is_file() else None
    viewer=a.root/"browser.json"
    if viewer.is_file():
        replay=load(viewer)
        audit["chrome_verification"]={k:{"canvases":v["canvas_count"],"video_elements":v["video_count"],
            "top_view_changes_projection":v["top_view_changes_projection"],"redraw":v["redraw"]} for k,v in replay.items()}
    html=(a.root/"viewer"/"blind-review.html").read_text(encoding="utf-8")
    payload=json.loads(re.search(r'<script id="payload" type="application/json">(.*?)</script>',html,re.S)[1])
    passed=all(set(row)=={"type","tick","views","case"} and all(set(view)=={"file","mark"} for view in row["views"]) for row in payload)
    if not passed or not 20<=len(payload)<=40:
        raise ValueError("Blind evaluation payload review failed")
    audit["delivery"]["verified_blind_payload_has_no_scores_or_predictions"]=passed
    save(a.public/"metrics.json",audit)
