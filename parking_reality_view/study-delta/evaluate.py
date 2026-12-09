"""Scoring is performed after field.py has closed all inference outputs."""
import argparse
from collections import Counter as Hist
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from delta import Counter, Event, Gate, ShortTracker, crossing
from field import read_records, save


def statistics(reference,pred):
    e=np.asarray(pred)-np.asarray(reference)
    return {"samples":len(e),"mae":float(np.abs(e).mean()),"rmse":float(np.sqrt((e*e).mean())),
        "exact":float((e==0).mean()),"within_one":float((np.abs(e)<=1).mean()),"within_two":float((np.abs(e)<=2).mean()),
        "max_abs":int(np.abs(e).max()),"final_signed_error":int(e[-1]),"mean_signed_error":float(e.mean()),
        "cumulative_signed_error_vehicle_samples":int(e.sum()),"integrated_abs_error_vehicle_seconds":int(np.abs(e[:-1]).sum()*10)}


def tick(text):
    time=0
    for part in text.split(":"):
        time=time*60+float(part)
    return round(time*2)


def historical(a):
    timeline={r["tick"]:r for r in read_records(a.field/"timeline.jsonl")}
    with a.truth.open(encoding="utf-8-sig",newline="") as f:
        source=list(csv.DictReader(f))
    index=[]
    for r in source:
        t=tick(r["timestamp"])
        if t in timeline and r["ground_truth_unique_vehicle_count"].strip():
            index.append((t,int(r["ground_truth_unique_vehicle_count"])))
    if len(index)<2 or index[0][0]!=0:
        raise ValueError("A true tick-zero initialization and later samples are required")
    if index[0][1]!=timeline[0]["counts"]["D_delta"]:
        raise ValueError("Seed differs from the sole authorized row")
    if any(b[0]-a[0]!=20 for a,b in zip(index,index[1:])):
        raise ValueError("Expected 10-second historical cadence")
    rows=[]
    for t,y in index[1:]:
        r=timeline[t]
        rows.append({"tick":t,"truth":y,"counts":r["counts"],"error":{k:p-y for k,p in r["counts"].items()}})
    names=list(rows[0]["counts"])
    report={k:statistics([r["truth"] for r in rows],[r["counts"][k] for r in rows]) for k in names}
    diffs=[(b[0],b[1]-a[1]) for a,b in zip(index,index[1:]) if a[1]!=b[1]]
    save(a.field/"evaluation-local.json",rows)
    return {"first_seed":index[0][1],"first_is_excluded_from_scores":True,"later_rows":len(rows),
        "final_truth":index[-1][1],"count_distribution":Hist(x for t,x in index[1:]),
        "historical_changes":{"number_of_adjacent_sample_changes":len(diffs),"positive":sum(d>0 for _,d in diffs),
            "negative":sum(d<0 for _,d in diffs),"semantics":"10-second aggregate changes; no event identity or physical crossing chronology.",
            "observed_delta_counter_response":0},
        "metrics":report,"field_entry_exit_precision":None,"field_entry_exit_recall":None,"field_event_latency_s":None,
        "source_scope":"Prior CSV label is unverified for whole physical facility, and A-C are non-deduplicated panel sums."}


def trajectory(side,lane=60):
    return [(lane,y) for y in ([75,84,92,100,108,116,125] if side=="IN" else [125,116,108,100,92,84,75])]


def event(t,key,side,gate="GATE",lane=60,data=None):
    return (t,key,side,gate,trajectory(side,lane) if data is None else data)


def scenarios():
    incoming=event(8,"first","IN")
    departing=event(18,"second","OUT")
    def row(truth,seen,**kw):
        return (truth,seen,kw)
    return {
        "clean_crossings":row([incoming,departing],[incoming,departing]),
        "missed_entry":row([incoming],[]),
        "missed_exit":row([departing],[]),
        "duplicate_entry":row([incoming],[incoming,incoming]),
        "duplicate_exit":row([departing],[departing,departing]),
        "false_episode_after_rekey":row([incoming],[incoming,event(13,"mistaken_new_episode","IN")]),
        "cross_camera_handoff":row([],[event(9,"handoff","IN",gate="PANEL_EDGE")]),
        "internal_movement":row([],[event(9,"interior","OUT",gate="INTERNAL")]),
        "long_park_occlusion":row([],[],length=3800),
        "simultaneous_entries":row([incoming,event(8,"parallel","IN",lane=130)],[incoming,event(8,"parallel","IN",lane=130)]),
        "simultaneous_exits":row([departing,event(18,"parallel","OUT",lane=130)],[departing,event(18,"parallel","OUT",lane=130)]),
        "initial_seed_wrong":row([],[],seed_offset=2),
        "restart_and_event_replay":row([incoming,departing],[incoming,departing],restart=13),
        "single_miss_long_drift":row([incoming],[],length=7400),
        "long_mixed_cumulative_errors":row([incoming,departing,event(90,"late","IN")],[incoming,event(52,"false","IN"),event(90,"late","IN")],length=7400),
        "canceling_event_errors":row([incoming],[event(18,"false_entry","IN")]),
        "partial_track_and_hover":row([],[event(7,"missing_other_side","IN",data=[(60,77),(60,89),(60,97)]),
                                          event(16,"touch","IN",data=[(60,76),(60,87),(60,98),(60,92),(60,80)])])}


def synthetic():
    initial_true=18
    results={}
    trajectories={}
    gate=Gate("GATE",(10,100),(200,100))
    for name,(ref,observations,settings) in scenarios().items():
        start=initial_true+settings.get("seed_offset",0)
        run=Counter(start)
        auxiliary=Counter(start)
        noisy=Counter(start)
        y=initial_true
        rows=[]
        stats=Hist()
        tp=0
        predicted=0
        measured_latency=[]
        seen_by_tick={}
        expected_by_tick={}
        for item in observations:
            seen_by_tick.setdefault(item[0]+3,[]).append(item)
        for item in ref:
            expected_by_tick.setdefault(item[0],[]).append(item)
        for t in range(settings.get("length",65)):
            if t==settings.get("restart"):
                with TemporaryDirectory() as folder:
                    path=Path(folder)/"state.json"
                    run.checkpoint(path)
                    run=Counter.restore(path)
                for item in [x for tt,g in seen_by_tick.items() if tt<t for x in g]:
                    _,key,sign,gat,_=item
                    stats[run.ingest(Event(t,gat,sign,key,"two_sided_crossing"),{gate.key})]+=1
            for item in expected_by_tick.get(t,[]):
                y+=1 if item[2]=="IN" else -1
            for tick0,key,intended,gat,points in seen_by_tick.get(t,[]):
                sign=crossing(gate,points)
                if not sign:
                    stats["NO_TWO_SIDED_CROSSING"]+=1
                    continue
                ev=Event(t,gat,sign,key,"two_sided_crossing")
                status=run.ingest(ev,{gate.key})
                auxiliary.ingest(ev,{gate.key})
                noisy.ingest(ev,{gate.key})
                stats[status]+=1
                if status=="ACCEPTED":
                    predicted+=1
                    if any(z[:4]==(tick0,key,intended,gat) for z in ref) and intended==sign:
                        tp+=1
                        measured_latency.append((t-tick0)/2)
            # Simulated independent, correctly scoped snapshot sensor. Its measurement law is separate from events.
            if t>=30 and t%30==0:
                auxiliary.correct(t,y,independent=True,scope_verified=True)
                sample=t//30
                if sample%5:
                    perturbation=(0,0,1,0,-1)[sample%5]
                    noisy.correct(t,y+perturbation,independent=True,scope_verified=True)
            rows.append({"tick":t,"truth":y,"D":run.current,"E_sensor_idealized":auxiliary.current,"E_sensor_noisy":noisy.current})
        stats_results={}
        for mode in ("D","E_sensor_idealized","E_sensor_noisy"):
            er=np.array([r[mode]-r["truth"] for r in rows])
            stats_results[mode]={"mae":float(np.abs(er).mean()),"rmse":float(np.sqrt((er*er).mean())),
                "max_abs":int(np.abs(er).max()),"final_signed_error":int(er[-1]),"absolute_error_seconds":float(np.abs(er).sum()/2)}
        results[name]={"ticks":len(rows),"event_status":stats,"truth_events":len(ref),"accepted":predicted,
                       "tp":tp,"fp":predicted-tp,"fn":len(ref)-tp,
                       "event_precision":tp/predicted if predicted else None,"event_recall":tp/len(ref) if ref else None,
                       "matched_event_delay_s":measured_latency,"counts":stats_results,
                       "restart_preserved":run.entered==1 and run.left==1 if name=="restart_and_event_replay" else None}
        trajectories[name]=rows
    assert results["duplicate_entry"]["event_status"]["DUPLICATE_EPISODE"]==1
    assert results["duplicate_exit"]["event_status"]["DUPLICATE_EPISODE"]==1
    assert results["single_miss_long_drift"]["counts"]["D"]["final_signed_error"]==-1
    assert results["restart_and_event_replay"]["restart_preserved"]
    assert results["simultaneous_entries"]["tp"]==2 and results["simultaneous_exits"]["tp"]==2
    online=ShortTracker("SYNTHETIC",[gate])
    gates=[]
    for t,(x,y) in enumerate(trajectory("IN")):
        _,emitted=online.candidates(t,[{"class":2,"box":[x-12,y-12,x+12,y]}])
        gates.extend(emitted)
    assert len(gates)==1 and gates[0].direction=="IN", "Short tracker did not report the verified gate"
    return results,trajectories


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("field","truth","out"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    cases,curves=synthetic()
    save(a.field/"synthetic-local.json",curves)
    save(a.out,{"historical":historical(a),"runtime":__import__("json").loads((a.field/"runtime.json").read_bytes()),
        "synthetic":{"scenario_count":len(cases),"short_tracker_gate_integration_passed":True,"reports":cases,"auxiliary_sensor":"Independent synthetic scope sensor every 15s, with both idealized and noisy/dropout arms; unavailable on this field recording."}})
