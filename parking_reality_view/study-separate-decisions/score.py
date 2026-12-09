"""Post-seal Work reconciliation and count evaluation."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import mean
import sys

from source import read,save,digest,CLOCK
from adjudicate import ledger_row

BASE=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(BASE/"study-local-sequential"))
from evaluate import restore, counts, tally, window_match, longest_high, aligned_truth, stats, TIMES


def origins_and_updates(adjudications,cut):
    frame=[v for v in adjudications.values() if v[0]["t"]<=cut]
    stage=[tuple(row for row in xs if row["t"]<=cut) for xs in frame]
    longest=[x[-1] for x in stage]
    return {"candidates_examined":len(stage),"last_state":dict(Counter(x["state"] for x in longest)),
            "last_reason":dict(Counter(x["reason"] for x in longest)),
            "origin_by_last_evidence":dict(Counter(x["origin"] for x in longest)),
            "origin_changed":sum(len({r["origin"] for r in xs})>1 for xs in stage)}


def comparable(reference,ledger,end):
    gold=[r for r in reference if r["t"]<=end]
    proposals=[r for r in ledger if r.get("parent") is None and r["t"]<=end]
    matches=window_match(gold,proposals)
    used=set(matches.values())
    return {"matched":len(matches),"reference":len(gold),"unmatched_local":len(proposals)-len(matches),
            "unmatched_work":len(gold)-len(matches),
            "extra_near_same_sign":sum(j not in used and any(r["delta"]==q["delta"] and abs(r["t"]-q["t"])<=5
                for r in gold) for j,q in enumerate(proposals))}


def cohort(ledgers,ref,series,true,end):
    last=TIMES.index(end)
    result={}
    for arm,rows in ledgers.items():
        vals=series[arm][:last+1]
        result[arm]={"unique":stats(vals,true["unique"][:last+1]),
                     "occupied":stats(vals,true["occupied"][:last+1]),
                     "published":tally(rows,end),"work_comparison":comparable(ref,rows,end)}
    return result


def previous_drop_diagnostic(reference,base,past,candidates,st):
    by_a=window_match(reference,base)
    by_b=window_match(reference,past)
    lost=[]
    for i,key in by_a.items():
        if i in by_b:
            continue
        row=base[key]
        r=reference[i]
        table=candidates.get(row.get("candidate"),{})
        record=st[i] if i<len(st) else {}
        lost.append({"case":i+1,"work_t":r["t"],"delta":r["delta"],"archived_auto_t":row["t"],
                     "camera":table.get("camera"),"old_local_cause":record.get("cause"),
                     "detected_slots":record.get("detection_slots_with_boxes"),
                     "moving_slots":record.get("moving_slots"),
                     "local_competing_links":record.get("competing_local_links"),
                     "same_identity_verified":None})
    return {"work_seen_by_A_not_B":len(lost),"reasons":dict(Counter(r["old_local_cause"] for r in lost)),
            "cases":lost}


def run(out,root,history):
    local=out/"inference-local.json"
    seal=read(out/"seal.json")
    if digest(local)!=seal["sha256"] or digest(out/"dense-packets-local.json")!=seal["dense_sha256"]:
        raise ValueError("The local inference and motion packet seals must match")
    data=read(local)
    state=data["state"]
    if data["frame_input_counts"]!={"2":2461,"5":6151} or [r["t"] for r in state["packet_log"]]!=CLOCK:
        raise ValueError("The whole video and 247 decision clocks are required")
    work,canceled,meta=restore(root)
    old_local=root/"local-sequential"/"resumed"
    path=old_local/"local-inference.json"
    if digest(path)!=read(old_local/"local-seal.json")["sha256"]:
        raise ValueError("The previous E engine is not sealed")
    B=read(path)["state"]["ledger"]
    source_data=data["candidates"]
    originals=[r for r in source_data.values() if r["source"]=="ARCHIVED_C"]
    A=[ledger_row(r,r["source_t"],"ARCHIVED_AUTO_PROPOSAL") for r in originals]
    ledger={"A":A,"B":B,**{k:state[k] for k in "CDEF"}}
    prediction={k:counts(rows) for k,rows in ledger.items()}
    prediction["Work"]=counts(work+[dict(x,parent=1) for x in canceled])
    truth=aligned_truth(history,TIMES)
    result={}
    for name,end in (("first_180",180),("full_1230",1230)):
        result[name]=cohort(ledger,work,prediction,truth,end)
        result[name]["work_reference"]=stats(prediction["Work"][:TIMES.index(end)+1],
                                               truth["unique"][:TIMES.index(end)+1])
    discovery=[ledger_row(r,r["source_t"],"MOTION_CANDIDATE_ONLY") for r in source_data.values()
               if r["source"] in ("ARCHIVED_C","GRAPH_5")]
    causes=previous_drop_diagnostic(work,A,B,source_data,read(old_local/"case-audit-local.json"))
    late={k:stats(v,truth["unique"],TIMES.index(910)) for k,v in prediction.items()}
    intervals={k:longest_high(seq,truth["unique"],ledger[k]) for k,seq in prediction.items() if k in ledger}
    work_case={}
    for arm,rows in [("discovery",discovery),*ledger.items()]:
        enumerated=[r for r in rows if r.get("parent") is None]
        resolved=window_match(work,enumerated)
        work_case[arm]=[{"case":i+1,"work_s":r["t"],"direction":r["delta"],
                         "local_s":enumerated[resolved[i]]["t"] if i in resolved else None}
                        for i,r in enumerate(work)]
    operations=Counter(r["reason"] for r in state["F"] if r["parent"] is not None)
    record={"observed_frames":data["frame_input_counts"],"packet_count":247,"resume":seal["resumes"],
            "cohorts":result,"discovery_only":{str(end):comparable(work,discovery,end) for end in (180,1230)},
            "adjudication":{str(end):origins_and_updates(state["adjudications"],end) for end in (180,1230)},
            "scene_motion_unresolved_packets":{k:len(v) for k,v in state["ambiguous"].items()},
            "same_identity_accuracy":None,"actual_facility_event_accuracy":None,"C_to_E_prior_audit":causes,
            "after_910":late,"overcount_runs":intervals,"correction_reasons":dict(operations),
            "correction_details_local":[r for r in state["F"] if r["parent"] is not None],
            "work_case_comparison":work_case,"seal":seal,"work_restored":meta}
    save(out/"metrics-local.json",record)
    save(out/"series-local.json",{"times":TIMES,"predictions":prediction,"reference":truth})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("out","root","history"):
        cli.add_argument(name,type=Path)
    run(**vars(cli.parse_args()))
