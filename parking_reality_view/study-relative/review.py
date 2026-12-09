"""Independent post-evaluation of sealed counts, plus known-truth synthetic perturbations."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from field import read_records,save
from relative import MODES, Relative,sha


def decode(value):
    t=0.
    for part in value.split(":"):
        t=t*60+float(part)
    return round(2*t)


def sign(value):
    return (value>0)-(value<0)


def counts_score(actual,estimate):
    d=np.asarray(estimate)-np.asarray(actual)
    good=d==0
    return {"n":len(d),"mae":float(np.mean(np.abs(d))),"rmse":float(np.sqrt(np.mean(d*d))),
        "exact_fraction":float(good.mean()),"within_one_fraction":float((np.abs(d)<=1).mean()),
        "max_abs_error":int(np.abs(d).max()),"final_error":int(d[-1]),"cumulative_signed_vehicle_samples":int(d.sum()),
        "cumulative_absolute_vehicle_samples":int(np.abs(d).sum()),
        "sampled_error_to_exact_transitions":int(np.count_nonzero(~good[:-1]&good[1:])),
        "negative_estimate_rows":int(np.count_nonzero(np.asarray(estimate)<0))}


def changes(ticks,truth,forecast,frames,mode):
    diff=[b-a for a,b in zip(truth,truth[1:])]
    change=[b-a for a,b in zip(forecast,forecast[1:])]
    true_steps=[k for k,x in enumerate(diff) if x]
    tp=sum(d!=0 and sign(d)==sign(p) for d,p in zip(diff,change,strict=True))
    detected=sum(p!=0 for p in change)
    any_hit=sum(d!=0 and p!=0 for d,p in zip(diff,change,strict=True))
    n_true=len(true_steps)
    up=sum(d>0 for d in diff)
    down=sum(d<0 for d in diff)
    within=0
    first_after=[]
    for k in true_steps:
        t0,t1=ticks[k:k+2]
        direction=sign(diff[k])
        initial=forecast[k]
        window=[i for i in range(t0+1,min(t1+20,len(frames)-1)+1) if sign(frames[i]["count"][mode]-initial)==direction]
        if window and window[0]<=t1:
            within+=1
        elif window:
            first_after.append((window[0]-t1)/2)
    return {"truth_changes":n_true,"predicted_changes":detected,"true_positive_unsigned":any_hit,"true_positive_correct_direction":tp,
        "precision_for_any_sample_change":any_hit/detected if detected else None,"recall_for_any_sample_change":any_hit/n_true,
        "precision_for_correct_direction":tp/detected if detected else None,"recall_for_correct_direction":tp/n_true,
        "increase_correct":sum(d>0 and p>0 for d,p in zip(diff,change,strict=True)),"increase_truth":up,
        "decrease_correct":sum(d<0 and p<0 for d,p in zip(diff,change,strict=True)),"decrease_truth":down,
        "wrong_change_on_stationary_interval":sum(d==0 and p!=0 for d,p in zip(diff,change,strict=True)),
        "correct_exact_change_value":sum(d!=0 and p==d for d,p in zip(diff,change,strict=True)),
        "interval_first_matching_direction_before_or_at_endpoint":within,
        "interval_first_matching_direction_after_endpoint_within_10s":first_after,
        "actual_physical_reaction_latency_s":None,
        "note":"The response timing is relative to a sampled endpoint and may be a detector fluctuation; physical event time is unavailable."}


def field(a):
    run=json.loads((a.root/"field"/"run.json").read_bytes())
    stream=a.root/"field"/"timeline.jsonl"
    if sha(stream)!=run["sealed_timeline_sha256"]:
        raise ValueError("Sealed prediction hash changed before evaluation")
    frames=list(read_records(stream))
    with a.history.open(encoding="utf-8-sig",newline="") as f:
        data=[(decode(x["timestamp"]),int(x["ground_truth_unique_vehicle_count"])) for x in csv.DictReader(f)]
    if data[0]!=(0,run["seed"]) or len(data)!=124:
        raise ValueError("Unexpected registered history sample or seed")
    ticks,truth=map(list,zip(*data,strict=True))
    reports={}
    lanes={mode:[frames[t]["count"][mode] for t in ticks] for mode in MODES}
    changes_ticks=[ticks[k+1] for k,(x,y) in enumerate(zip(truth,truth[1:])) if x!=y]
    for mode,v in lanes.items():
        m=counts_score(truth[1:],v[1:])
        m["count_direction"]=changes(ticks,truth,v,frames,mode)
        m["passes_pre_registered_field_proxy_gate"]=m["mae"]<counts_score(truth[1:],lanes[MODES[0]][1:])["mae"] and (
            m["count_direction"]["increase_correct"]>0 and m["count_direction"]["decrease_correct"]>0)
        m["change_endpoint_mae"]=float(np.mean([abs(truth[t//20]-frames[t]["count"][mode]) for t in changes_ticks]))
        reports[mode]=m
    save(a.root/"review-labels-local.json",[{"tick":t,"truth":y,"count":frames[t]["count"],"raw":frames[t]["raw"],
        "changed":i>0 and y!=truth[i-1]} for i,(t,y) in enumerate(data)])
    alt={}
    for seed in (14,16,18,20,22):
        alt[str(seed)]={mode:counts_score(truth[1:],[x+(seed-run["seed"]) for x in v[1:]]) for mode,v in lanes.items()}
    raw_steps=0
    weak_transition=0
    motion_transition=0
    bright_transition=0
    cochange=0
    opposed=0
    for earlier,later in zip(frames,frames[1:]):
        delta=np.subtract(later["raw"],earlier["raw"])
        if np.any(delta):
            raw_steps+=1
            cochange+=int(np.count_nonzero(delta)>1)
            opposed+=bool(np.any(delta>0) and np.any(delta<0))
            for i,x in enumerate(delta):
                if x:
                    prev=earlier["image_proxies"][i]
                    obs=later["image_proxies"][i]
                    weak_transition+=bool(obs["weak_count"] or prev["weak_count"])
                    motion_transition+=obs["active"]
                    bright_transition+=abs(obs["global_luma_shift"])>12 or obs["bright_mask_change"]>.045
    diagnostics={"ticks_with_raw_panel_count_change":raw_steps,"raw_cochange_ticks":int(cochange),"raw_opposed_camera_change_ticks":int(opposed),
        "changed_camera_ticks_with_low_confidence_box":weak_transition,"changed_camera_ticks_with_motion_proxy":motion_transition,
        "changed_camera_ticks_with_bright_exposure_proxy":bright_transition,
        "overlap_ambiguity_ticks":sum(line["overlap_ambiguous"] for line in frames),
        "semantic_events_and_sensor_offsets_verified":False}
    return {"run":run,"historical":{"reports":reports,"seed_sensitivity":alt,"fixed_19_posthoc_only":counts_score(truth[1:],[19]*123),
        "source_scope":"Aggregate history with unresolved unique-count definition. Tick zero excluded from all error statistics.",
        "change_intervals":len(changes_ticks),"actual_parking_entry_exit_truth":None},
        "temporal_proxy_diagnostics":diagnostics}


def synthetic(a):
    archetypes={
      "large_real_plus_then_minus":((8,0,0),(3,0,0),8,3,True,False),
      "same_change_two_views":((4,4,0),(0,0,0),4,0,True,False),
      "distinct_simultaneous_vehicles":((4,4,0),(0,0,0),8,0,True,False),
      "internal_transfer":((4,-4,0),(0,0,0),0,0,True,False),
      "persistent_occlusion":((-4,0,0),(-4,0,0),0,0,True,False),
      "glare_detector_shift_no_motion":((6,0,0),(0,0,0),0,0,False,False),
      "clear_independent_gate":((4,4,0),(0,0,0),4,0,True,True),
      "short_reflection_pulse":((4,0,0),(0,0,0),0,0,False,False),
    }
    traces={}
    summary={}
    for name,(mid,end,mid_truth,end_truth,active,boundary) in archetypes.items():
        series=[]
        anchor=np.array([9,12,11])
        for t in range(130):
            change=mid if 20<=t<75 else end if t>=75 else [0,0,0]
            if name=="short_reflection_pulse" and t>=23:
                change=end
            y=18+(mid_truth if 20<=t<75 else end_truth if t>=75 else 0)
            gate=(mid_truth if 20<=t<75 else end_truth if t>=75 else 0) if boundary else 0
            motion=active and (20<=t<32 or 75<=t<87)
            series.append((anchor+change,y,gate,motion))
        scores={}
        for seed in (14,16,18,20,22):
            estimator=Relative(seed,anchor)
            estimates={mode:[] for mode in MODES}
            ys=[]
            for t,(counts,y,g,motion) in enumerate(series):
                all_modes,_=estimator.step(t,counts,[motion]*3,g)
                for mode,v in all_modes.items():
                    estimates[mode].append(v)
                ys.append(y)
            scores[str(seed)]={mode:counts_score(ys,estimates[mode]) for mode in MODES}
            if seed==18:
                traces[name]={"truth":ys,"prediction":estimates}
        summary[name]=scores
    assert summary["same_change_two_views"]["18"]["F_overlap"]["final_error"]==0
    assert traces["clear_independent_gate"]["prediction"]["G_hybrid"][36]==22
    assert traces["distinct_simultaneous_vehicles"]["prediction"]["F_overlap"][40]==22
    save(a.root/"synthetic-traces.json",traces)
    return {"scenarios":len(summary),"seeds":[14,16,18,20,22],"results":summary,
        "scope":"Synthetic count tuples have known unique truth; the independent gate is only simulated."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","history","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    results=field(a)
    results["synthetic"]=synthetic(a)
    fast=a.root/"native"/"metrics.json"
    if fast.is_file():
        results["native_probe"]=json.loads(fast.read_bytes())
    save(a.out,results)
