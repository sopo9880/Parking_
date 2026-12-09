"""Post-seal historical and temporal evidence comparison."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

from survey import CAMS,COUNT

sys.path.append(str(Path(__file__).resolve().parent.parent/"study-direct-count"))
from score import score

WORK_SHA="3fa19b6ac569bf77f8bba4bc9a6230f5192a5032942be2a264f2ce28d7b43497"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def counts(seed,events,times):
    identities={entry["id"] for entry in events}
    if len(identities)!=len(events):
        raise ValueError("Duplicate scope events")
    if any(e["delta"] not in [-1,1] for e in events):
        raise ValueError("Invalid scope delta")
    result=[seed+sum(e["delta"] for e in events if e["time_s"]<=t) for t in times]
    if any(n<0 for n in result):
        raise ValueError("Scope evidence would yield a negative inventory")
    return result


def move_summary(work,automatic):
    out=[]
    for episode in work["events"]:
        for cam,start,end in episode["segments"]:
            grid=set(range(round(start*2),round(end*2)+1))
            candidates=[]
            for e in automatic["tracks"][cam]:
                path={round(x["time_s"]*2) for x in e["path"]}
                moving={round(x["time_s"]*2) for x in e["path"] if x["state"] in ("MOVING","MOTION_ONSET")}
                captured=grid & path
                if captured and grid & moving:
                    candidates.append((len(captured),e,captured))
            best=max(candidates,key=lambda item:item[0],default=None)
            union=set().union(*(x[2] for x in candidates))
            out.append({
                "case":episode["id"],"camera":cam,"manual_outcome":episode["outcome"],
                "timed_motion_candidates":len(candidates),"union_coverage":len(union)/len(grid),
                "single_track_coverage":best[0]/len(grid) if best else 0.,
                "best_candidate_state":best[1]["outcome"] if best else None,
            })
    return out


def run(work,automatic,pixels,history,prior,local,public,seed,flow=None):
    if digest(work)!=WORK_SHA:
        raise ValueError("Visual evidence seal mismatch")
    visual,replay,audit=map(read,(work,automatic,pixels))
    if replay["footage_ticks"]!=COUNT or audit["frames_per_camera"]!=COUNT:
        raise ValueError("Whole-video inference incomplete")
    seal={"work":digest(work),"automatic":digest(automatic)}
    guarded=read(flow) if flow else None
    if guarded:
        if guarded["footage_ticks"]!=COUNT or not guarded["settings"].get("flow_guard"):
            raise ValueError("Guard run is incomplete")
        seal["flow"]=digest(flow)
    write(local/"evaluation-seals.json",seal)

    times=list(range(0,1231,10))
    with history.open(encoding="utf-8-sig",newline="") as file:
        historical=list(csv.DictReader(file))
    stamps=[]
    for row in historical:
        m,s=map(int,row["timestamp"].split(":"))
        stamps.append(m*60+s)
    if stamps!=times:
        raise ValueError("History does not match sample grid")
    truth=[int(r["ground_truth_unique_vehicle_count"]) for r in historical]
    if truth[0]!=seed:
        raise ValueError("The evaluation must use the separately declared initial count")
    confirmed=[{"id":e["id"],"time_s":e["end"],"delta":e["confirmed_external_delta"]}
               for e in visual["events"] if e["confirmed_external_delta"]]
    likely=confirmed+[{"id":e["id"],"time_s":e["end"],"delta":e["likely_external_delta"]}
                      for e in visual["events"] if not e["confirmed_external_delta"] and e["likely_external_delta"]]
    automatic_events=replay["scope_events"]
    methods={"A_fixed_18":[seed]*len(times),"B_work_confirmed":counts(seed,confirmed,times),
             "C_work_likely_included":counts(seed,likely,times),"D_auto_verified":counts(seed,automatic_events,times)}
    overlap=[]
    for i,t in enumerate(times[1:],1):
        active=[e["id"] for e in visual["events"] if e["start"]<=t and e["end"]>t-10]
        overlap.append({"time_s":t,"delta":truth[i]-truth[i-1],"visually_traced_episodes":active})
    compare=move_summary(visual,replay)
    chosen=[x for e in visual["events"] if e["outcome"] in {"PARKED","RELOCATED_AND_PARKED","RETURN_TO_ROW"} for x in (e["id"],)]
    local_series={"times":times,"history":truth,"methods":methods,"intervals":overlap,"segment_overlap":compare}
    write(local/"scoring-local.json",local_series)
    lo=read(prior)["seeded_history_metrics"]
    automatic_tracks={cam:dict(Counter(x["outcome"] for x in replay["tracks"][cam])) for cam in CAMS}
    metrics={
        "seals":seal,"historical_rows":len(times),"initial_count":seed,
        "source_size":audit["source_size"],"panel_size":audit["panel_size"],"fps":replay["fps"],
        "panel_frames":COUNT*len(CAMS),"maximum_original_pts_age_s":audit["max_source_age_s"],
        "work_visual_scope":visual["protocol"]["visual_scope"],
        "work_movement_episodes":len(visual["events"]),
        "work_state_counts":dict(Counter(e["outcome"] for e in visual["events"])),
        "manual_visual_segments":len(compare),
        "temporal_comparison":{
            "at_least_one_timed_motion_track":sum(x["timed_motion_candidates"]>0 for x in compare),
            "at_least_two_temporal_candidates":sum(x["timed_motion_candidates"]>1 for x in compare),
            "single_track_coverage_at_least_half":sum(x["single_track_coverage"]>=.5 for x in compare),
            "median_best_single_coverage":sorted(x["single_track_coverage"] for x in compare)[len(compare)//2],
            "parking_segment_count":sum(x["case"] in chosen for x in compare),
            "parking_segment_best_candidate_parked":sum(x["case"] in chosen and
                    x["best_candidate_state"]=="PARKED_CANDIDATE" for x in compare),
            "vehicle_association_verified":False,
        },
        "historical_interval_overlap":{
            "changed_n":sum(x["delta"]!=0 for x in overlap),
            "changed_with_work_movement":sum(x["delta"]!=0 and bool(x["visually_traced_episodes"]) for x in overlap),
            "steady_n":sum(x["delta"]==0 for x in overlap),
            "steady_with_work_movement":sum(x["delta"]==0 and bool(x["visually_traced_episodes"]) for x in overlap),
        },
        "counter_scores":{key:score(truth,values,skip_first=True) for key,values in methods.items()},
        "previous_count_controls_from_00926d6":{
            "work_offline_relative":lo["previous_work_offline"],"raw_yolo_relative":lo["archive_direct_sum"]},
        "scope_events_summary":{key:{"enter":sum(e["delta"]>0 for e in rows),
                                      "exit":sum(e["delta"]<0 for e in rows)}
            for key,rows in (("work_confirmed",confirmed),("work_likely_included",likely),("automatic",automatic_events))},
        "automatic_track_outcomes":automatic_tracks,
        "automatic_current_cross_camera_pairs":len(replay["cross_camera_candidates"]),
        "automatic_cross_camera_multi_tick_pairs":sum(p["support_ticks"]>=2 for p in replay["cross_camera_candidates"]),
        "automatic_execution":replay["runtime"],"detector_calls":replay["detector_calls"],
        "automatic_settings":replay["settings"],"independent_event_precision":None,"independent_event_recall":None,
    }
    if guarded:
        checked=move_summary(visual,guarded)
        metrics["flow_guard_trial"]={
            "scope_event_n":len(guarded["scope_events"]),
            "counter_score":score(truth,counts(seed,guarded["scope_events"],times),skip_first=True),
            "tracks_by_camera":{cam:dict(Counter(x["outcome"] for x in guarded["tracks"][cam])) for cam in CAMS},
            "matched_windows":sum(x["timed_motion_candidates"]>0 for x in checked),
            "multiple_candidates":sum(x["timed_motion_candidates"]>1 for x in checked),
            "single_track_half_coverage":sum(x["single_track_coverage"]>=.5 for x in checked),
            "cross_camera_candidates":len(guarded["cross_camera_candidates"]),
            "cross_camera_multi_tick":sum(p["support_ticks"]>=2 for p in guarded["cross_camera_candidates"]),
            "flash_window_starts_before":sum(707<=t["start_s"]<=710 for tracks in replay["tracks"].values() for t in tracks),
            "flash_window_starts_after":sum(707<=t["start_s"]<=710 for tracks in guarded["tracks"].values() for t in tracks),
            "detector_calls":guarded["detector_calls"],"runtime":guarded["runtime"],
        }
        local_series["flow_segment_overlap"]=checked
        write(local/"scoring-local.json",local_series)
    public.mkdir(exist_ok=True,parents=True)
    write(public/"metrics.json",metrics)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("work","automatic","pixels","history","prior","local","public"):
        p.add_argument(n,type=Path)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--flow",type=Path)
    run(**vars(p.parse_args()))
