"""Restore the sealed Work ledger and compare it to completed local inference."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
from statistics import mean,median
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

from packet_engine import CAMS,read,save,digest,packet_clock,witness

BASE=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(BASE/"study-temporal-field"))
from score import stats, aligned_truth

TIMES=list(range(0,1231,10))
WORD_NAMES={"TL":"top_left","BL":"bottom_left","BR":"bottom_right",
            "좌상":"top_left","좌하":"bottom_left","우하":"bottom_right"}


def scope(note,label):
    # Use the textual camera references in the archived cue only for evaluation.
    # If a packet contains two statements, use the statement mentioning this event.
    clauses=re.split(r"[.;]",note)
    relevant=[p for p in clauses if re.search(r"(?<![a-zA-Z])"+re.escape(label)+r"(?![a-zA-Z])",p)]
    text=" ".join(relevant or [note])
    names={camera for token,camera in WORD_NAMES.items()
           if re.search(r"(?<![a-zA-Z])"+token+r"(?![a-zA-Z])",text)}
    return sorted(names)


def restore(local):
    initial=local/"causal-provisional"/"journal-sealed.json"
    folder=local/"causal-provisional-full"
    continuous=folder/"continuation-sealed.jsonl"
    archived=read(BASE/"reports"/"parking-causal-provisional-full"/"metrics.json")
    hashes={"base":digest(initial),"continuation":digest(continuous)}
    if (hashes["base"]!=archived["base_journal_sha256"] or
        hashes["continuation"]!=archived["continuation_sha256"] or
        hashes["continuation"]!=(folder/"continuation.sha256").read_text().strip()):
        raise ValueError("Work observation journal did not match cbfb627 and ed8941f")
    first=read(initial)
    follow=[json.loads(row) for row in continuous.read_text(encoding="utf-8").splitlines()]
    journal=first+follow
    if [row[0] for row in first]!=list(range(0,181,5)) or [row[0] for row in follow]!=list(range(185,1231,5)):
        raise ValueError("Sealed Work packet clock changed")
    moves=[]
    active={}
    cancels=[]
    for released,note,records in journal:
        for label,operation,cue in records:
            token=operation.strip()
            sign=token.removeprefix("cancel_")
            key=label,sign
            if sign not in ("+","-") or cue>released:
                raise ValueError("Invalid Work entry")
            if token.startswith("cancel_"):
                start=active.pop(key)
                cancels.append({"incident":label,"delta":-start["delta"],"t":released,"seen":cue})
                continue
            if key in active:
                raise ValueError("Duplicate Work entry")
            row={"incident":label,"delta":1 if sign=="+" else -1,"t":released,"seen":cue,
                 "cams_in_note":scope(note,label)}
            active[key]=row
            moves.append(row)
    samples=sum(len(times) for _,times in packet_clock())
    if len(journal)!=247 or samples!=739 or Counter(r["delta"] for r in moves)!={1:10,-1:8}:
        raise ValueError("Work observations did not reproduce archival totals")
    return moves,cancels,{"packet_count":len(journal),"sampled_video_times":samples,
                           "initial_packets":len(first),"hashes":hashes}


def counts(rows):
    return [18+sum(r["delta"] for r in rows if r["t"]<=t) for t in TIMES]


def masked_stats(series,reference,start,end):
    return stats(series[:end+1],reference[:end+1],start)


def window_match(reference,local):
    if not reference or not local:
        return {}
    # Dummy exits allow unmatched rows and prioritize sign-consistent pairs.
    delta=np.abs(np.subtract.outer([x["t"] for x in reference],[x["t"] for x in local]))
    signs=np.equal.outer([x["delta"] for x in reference],[x["delta"] for x in local])
    costs=np.where((delta<=5)&signs,delta,100.)
    costs=np.column_stack((costs,np.full((len(reference),len(reference)),30.)))
    a,b=linear_sum_assignment(costs)
    return {int(i):int(j) for i,j in zip(a,b) if j<len(local) and costs[i,j]<30.}


def trace_cases(reference,automatic,state):
    local_matches=window_match(reference,automatic)
    used=set(local_matches.values())
    reports=[]
    first_publish={}
    for pkt in state["snapshots"]:
        for view in pkt["views"]:
            for key in view["updated_events"]:
                first_publish.setdefault(key,view["t"])
    for i,work in enumerate(reference):
        chosen=automatic[local_matches[i]] if i in local_matches else None
        seen=[e for pkt in state["snapshots"] for e in pkt["views"]
              if (not work["cams_in_note"] or e["camera"] in work["cams_in_note"])
              and work["seen"]-2<=e["t"]<=work["t"]]
        neighbors=[(key,e) for key,e in state["events"].items() if
                   (not work["cams_in_note"] or e["camera"] in work["cams_in_note"])
                   and first_publish[key]<=work["t"] and any(work["seen"]-2<=x["t"]<=work["t"] for x in e["frames"])]
        around=[r for j,r in enumerate(automatic) if j not in used and
                r["delta"]==work["delta"] and abs(r["t"]-work["t"])<=5]
        if chosen:
            reason="SIGN_AND_TIME_WINDOW"
        elif not any(x["detections"] for x in seen):
            reason="NO_DETECTION_IN_EVALUABLE_WINDOW"
        elif not neighbors:
            reason="DETECTIONS_BUT_NO_LOCAL_MOVING_EPISODE"
        elif work["delta"]>0 and not any(e["origin"]=="EDGE_APPEARANCE" for _,e in neighbors):
            reason="LOCAL_ORIGIN_UNCERTAIN_OR_EXISTING"
        elif work["delta"]<0 and not any(witness([o for o in event["frames"]
                                  if work["seen"]-5<=o["t"]<=work["t"]],False)
                                  for _,event in neighbors):
            reason="NO_CURRENT_OUTWARD_EVIDENCE"
        else:
            reason="LOCAL_EPISODE_EXISTS_WITHOUT_SAME_PACKET_PROPOSAL"
        reports.append({"reference":work,"local_proposal":chosen,"cause":reason,
            "detection_slots_with_boxes":sum(x["detections"]>0 for x in seen),
            "moving_slots":sum(x["motion_evidence"]>0 for x in seen),
            "flow_witness_slots":sum(x["pixel_motion"]>0 for x in seen),
            "cameras_with_local_movement":sorted({x["camera"] for x in seen if x["motion_evidence"]}),
            "competing_local_links":sum(x["ambiguous_links"] for x in seen),
            "motion_incident_count":len(neighbors),"candidate_origins":dict(Counter(e["origin"] for _,e in neighbors)),
            "same_sign_unmatched_nearby":len(around),
            "same_target_detection_verified":None})
    return reports,{"matched":len(local_matches),"unmatched_work":len(reference)-len(local_matches),
            "unmatched_local":len(automatic)-len(used),"extra_same_sign_near_reference":
            len({j for j,r in enumerate(automatic) if j not in used and any(
                x["delta"]==r["delta"] and abs(x["t"]-r["t"])<=5 for x in reference)}),
            "current_packet_delta_median_s":median([r["local_proposal"]["t"]-r["reference"]["t"]
                    for r in reports if r["local_proposal"]]) if local_matches else None,
            "reasons":dict(Counter(r["cause"] for r in reports))}


def longest_high(series,historical,rows):
    start=end=0
    best=(0,0)
    for i,(a,b) in enumerate(zip(series,historical,strict=True)):
        if a>b:
            if not end:
                start=i
            end=i+1
            if end-start>best[1]-best[0]:
                best=start,end
        else:
            end=0
    lo,hi=best
    if not hi:
        return {"samples":0}
    return {"samples":hi-lo,"start_s":TIMES[lo],"last_s":TIMES[hi-1],
            "signed_sum":sum(series[i]-historical[i] for i in range(lo,hi)),
            "entry_count":series[lo],"entry_history":historical[lo],
            "last_count":series[hi-1],"last_history":historical[hi-1],
            "prior_ledger_delta":sum(r["delta"] for r in rows if r["t"]<=TIMES[lo]),
            "later_ledger_rows":[r for r in rows if TIMES[lo]<r["t"]<=TIMES[hi-1]]}


def tally(rows,end):
    subset=[r for r in rows if r["t"]<=end]
    actual=[r for r in subset if r.get("parent") is None]
    delays=[r["t"]-r["seen"] for r in actual]
    return {"plus":sum(r["delta"]>0 for r in actual),"minus":sum(r["delta"]<0 for r in actual),
            "corrections":len(subset)-len(actual),"median_publication_delay_s":median(delays) if delays else None}


def score(out,local,history):
    path=out/"local-inference.json"
    seal=read(out/"local-seal.json")
    if seal["sha256"]!=digest(path):
        raise ValueError("Local inference must be sealed before Work or history can be read")
    run=read(path)
    if run["schedule"]!={str(t):frames for t,frames in packet_clock()}:
        raise ValueError("Observation alignment differs from frozen Work structure")
    state=run["state"]
    proposals=[r for r in state["ledger"] if r["parent"] is None]
    work,cancel,reference=restore(local)
    previous=local/"causal-auto"/"2fps"
    if read(previous/"seal.json")["replay_sha256"]!=digest(previous/"replay.json"):
        raise ValueError("Previous automatic event counter changed")
    old=read(previous/"replay.json")["manager"]["ledger"]
    automatic=[{**r,"seen":r["observed_s"],"parent":None} for r in old]
    automatic+=[{"t":r["reversed_s"],"delta":-r["delta"],"seen":r["t"],"parent":r["id"]}
                for r in old if r["reversed_s"] is not None]
    stability=local/"temporal-field"/"stability.json"
    if read(stability.with_name("stability-seal.json"))["sha256"]!=digest(stability):
        raise ValueError("Temporal persistence count differs from its seal")
    temporal=read(stability)["fps"]["2"]
    tracks=[{**r,"t":r["time"],"seen":r["first_candidate"],"parent":None} for r in temporal["conditional_changes"]]
    observations={"A_fixed":[],"B_work":work+[dict(r,parent=1) for r in cancel],"C_auto":automatic,
                  "D_graph_persistence":tracks,"E_local":state["ledger"]}
    predictions={k:counts(v) for k,v in observations.items()}
    if predictions["D_graph_persistence"]!=temporal["predictions"]["seed18_motion_persistence"]:
        raise ValueError("Graph persistence replay differs from its archived output")
    if predictions["E_local"]!=[r["estimated_count"] for r in state["snapshots"] if r["t"]%10==0]:
        raise ValueError("Local replay differs from saved packet count")
    true=aligned_truth(history,TIMES)
    aggregate={}
    for name,start,end in (("first_180_s",1,18),("full_1230_s",1,123)):
        aggregate[name]={k:{"unique":masked_stats(seq,true["unique"],start,end),
                 "occupied":masked_stats(seq,true["occupied"],start,end),
                 "events":tally(observations[k],TIMES[end])} for k,seq in predictions.items()}
    ref=aggregate["full_1230_s"]["B_work"]["unique"]
    if (round(ref["mae"],3),ref["exact"],ref["exact_change"])!=(.577,83,6):
        raise ValueError("Work score does not reproduce ed8941f")
    discrepancies,match=trace_cases(work,proposals,state)
    others={k:len(window_match(work,[r for r in observations[k] if r.get("parent") is None]))
            for k in ("A_fixed","C_auto","D_graph_persistence","E_local")}
    early=trace_cases([x for x in work if x["t"]<=180],[x for x in proposals if x["t"]<=180],state)[1]
    diagnostics={"whole":match,"first_180_s":early,"archived_method_window_matches":others,
                  "known_vehicle_accuracy":None}
    late={k:longest_high(v,true["unique"],observations[k]) for k,v in predictions.items()}
    if (late["B_work"]["samples"],late["B_work"]["start_s"])!=(33,910):
        raise ValueError("Archived late overcount did not reproduce")
    summaries=Counter()
    for row in state["snapshots"]:
        summaries.update(row["branches"])
    output={"work_restoration":reference,"scope_accuracy":None,"local_seal":seal,
            "local_events_total":len(state["events"]),
            "local_origins":dict(Counter(r["origin"] for r in state["events"].values())),
            "packet_branch_observations":dict(summaries),"cohorts":aggregate,
            "event_comparison":diagnostics,"longest_overcount":late}
    save(out/"metrics-local.json",output)
    save(out/"case-audit-local.json",discrepancies)
    save(out/"counts-local.json",{"times":TIMES,"predictions":predictions,"truth":true})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("out","local","history"):
        cli.add_argument(k,type=Path)
    score(**vars(cli.parse_args()))
