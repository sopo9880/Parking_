
"""Instrument the frozen manager while replaying cached 2 FPS observations."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get("PARKING_FROZEN_ENGINE",str(HERE.parent / "study-causal-auto")))

import run
from manager import AMBIGUITY_MARGIN, MAX_LINK_GAP, SYNC_MIN, EventManager, association, looks
from zones import approach_vector, directed_border, probe
from motion import SIZE, position

GATES = ("retained_pair", "within_time", "not_still", "current_witness",
         "class_match", "appearance_available", "appearance_pass", "paired_speed_samples",
         "speed_variation", "shared_motion", "speed_correlation", "mutual_winner", "linked")


def speed_evidence(a, b):
    """Determine the furthest result of the same per-lag speed tests."""
    stages = set()
    maximum_samples, best_correlation = 0, None
    for lag in range(-2,3):
        samples = [(speed,b.get(str(int(key)+lag))) for key,speed in a.items()]
        samples = [(x,y) for x,y in samples if y is not None]
        maximum_samples = max(maximum_samples,len(samples))
        if len(samples) < 8:
            continue
        stages.add("paired_speed_samples")
        x,y = np.array(samples).T
        if min(x.std(),y.std()) < .08:
            continue
        stages.add("speed_variation")
        if ((x>.20)&(y>.20)).sum() < 4:
            continue
        stages.add("shared_motion")
        corr = float(np.corrcoef(x,y)[0,1])
        best_correlation = corr if best_correlation is None else max(best_correlation,corr)
        if corr >= SYNC_MIN:
            stages.add("speed_correlation")
    return stages,maximum_samples,best_correlation


class Diagnostics(EventManager):
    def __init__(self):
        super().__init__()
        self.lifetimes = {}
        self.pairs = {}
        self.observation_counts = Counter()
        self.independent = Counter()
        self.proposals = []
        self.closures = {}
        self.geometry = {}
        self.aligned = {}
        self.alignment_counts = Counter()
        self.alignment_pairs = defaultdict(set)

    def step(self,t,updates):
        for key,item in updates.items():
            lifetime = self.lifetimes.setdefault(key,{"published_s":t,"opening":item})
            lifetime["closing"] = item
            if item["inward"] and "first_inward_s" not in lifetime:
                lifetime["first_inward_s"] = t
            if item["reason"]:
                self.closures.setdefault(key,t)
        super().step(t,updates)

    def connect(self,t):
        data=self.data
        checked=set()
        for a,b in combinations(sorted(data["tracks"]),2):
            left,right=data["tracks"][a],data["tracks"][b]
            if left["camera"] == right["camera"] or data["owners"][a] == data["owners"][b]:
                continue
            pair=self.pairs.setdefault((a,b),{"stages":set(),"independent":set(),
                                              "ticks":0,"best_samples":0,"best_corr":None,"gated_samples":0,"gated_corr":None})
            pair["ticks"]+=1
            stage={"retained_pair"}
            eligible=t-min(left["last"],right["last"])<=MAX_LINK_GAP
            not_still=all(i["reason"]!="STILL" for i in (left,right))
            if eligible:
                stage.add("within_time")
                if not_still:
                    stage.add("not_still")
                    if max(left["last"],right["last"])==t:
                        stage.add("current_witness")
            if "current_witness" in stage:
                same_class=left["class"]==right["class"]
                have_appearance=bool(left["appearance"] and right["appearance"])
                distance=looks(left,right)
                appearance_pass=distance is not None and distance<=.28
                speed,samples,corr=speed_evidence(left["speeds"],right["speeds"])
                aligned_left,aligned_right=self.aligned[a],self.aligned[b]
                aligned_flags={"eligible"}
                if same_class and aligned_left and aligned_right:
                    aligned_flags.add("available")
                    if looks({**left,"appearance":aligned_left},{**right,"appearance":aligned_right})<=.28:
                        aligned_flags.add("pass")
                        aligned_flags.update(speed)
                self.alignment_counts.update(aligned_flags)
                self.alignment_pairs[a,b].update(aligned_flags)
                pair["best_samples"]=max(pair["best_samples"],samples)
                if corr is not None:
                    pair["best_corr"]=corr if pair["best_corr"] is None else max(pair["best_corr"],corr)
                blockers=set()
                if not same_class: blockers.add("class")
                if not have_appearance: blockers.add("missing_appearance")
                if same_class and have_appearance and not appearance_pass: blockers.add("appearance_distance")
                if not speed: blockers.add("insufficient_paired_speed")
                elif "speed_variation" not in speed: blockers.add("weak_speed_variation")
                elif "shared_motion" not in speed: blockers.add("weak_shared_motion")
                elif "speed_correlation" not in speed: blockers.add("low_speed_correlation")
                self.independent.update(blockers)
                pair["independent"].update(blockers)
                if same_class:
                    stage.add("class_match")
                    if have_appearance:
                        stage.add("appearance_available")
                        if appearance_pass:
                            stage.add("appearance_pass")
                            stage.update(speed)
                            pair["gated_samples"]=max(pair["gated_samples"],samples)
                            if corr is not None:
                                old=pair["gated_corr"]
                                pair["gated_corr"]=corr if old is None else max(old,corr)
                matched="speed_correlation" in stage
                if matched != (association(left,right) is not None):
                    raise RuntimeError("Gate tracing disagrees with frozen association")
                if matched:
                    checked.add((a,b))
            pair["stages"].update(stage)
            self.observation_counts.update(stage)
        previous=len(data["links"])
        super().connect(t)
        options={row["track"]:row["options"] for row in data["candidates"]}

        def winner(key):
            values=options.get(key,[])
            if values and (len(values)==1 or values[0][0]-values[1][0]>=AMBIGUITY_MARGIN):
                return values[0][1]
            return None

        for a,b in checked:
            if winner(a)==b and winner(b)==a:
                self.pairs[a,b]["stages"].add("mutual_winner")
                self.observation_counts["mutual_winner"]+=1
        for link in data["links"][previous:]:
            pair=tuple(sorted(link["tracks"]))
            if pair in self.pairs:
                self.pairs[pair]["stages"].add("linked")
                self.observation_counts["linked"]+=1

    def propose(self,group,delta,t,item):
        before=len(self.data["ledger"])
        super().propose(group,delta,t,item)
        if len(self.data["ledger"])==before:
            return
        tracks=self.data["tracks"]
        members=self.data["groups"][group]["members"]
        key=f"{item['camera']}:{item['local_track']}"
        support=[key2 for key2,other in tracks.items() if other["camera"]!=item["camera"]
                 and other["last"]==t and not other["reason"]]
        self.proposals.append({"id":before+1,"members":list(members),"key":key,"delta":delta,"t":t,
                  "first_s":item["first"],"last_s":item["last"],"origin_zone":item["origin_zone"],
                  "end_zone":item["zone"],"reason":item["reason"],"other_current_tracks":support,
                  "geometry":self.geometry[key]})

    def capture_snapshot(self,cam,item,reason,mask,t,get_gray):
        result=run_snapshot(cam,item,reason,mask,t,get_gray)
        path=item["path"]
        early=[(sec,row) for sec,row in path if sec<=result["first"]+4]
        late=[(sec,row) for sec,row in path if sec>=result["last"]-4]
        at_end=bool(reason)
        segment=late if at_end else early
        eligible=late[-3:] if at_end else early[:3]
        self.geometry[f"{cam}:{item['id']}"]={
            "directed_border":bool(directed_border(segment,at_end)),
            "connector_vector":bool(any(probe(mask,position(row))=="E" for _,row in eligible)
                                    and approach_vector(segment,at_end) is not None)}
        signatures=[]
        for sec,row in late[::-2][:4]:
            frame=get_gray(sec,cam)
            h,w=frame.shape
            x1,y1,x2,y2=row[:4]
            aligned=run.gray_signature(frame,[x1*w/SIZE[0],y1*h/SIZE[1],x2*w/SIZE[0],y2*h/SIZE[1]])
            if aligned:
                signatures.append(aligned)
        self.aligned[f"{cam}:{item['id']}"]=np.mean(signatures,axis=0).tolist() if signatures else []
        return result


run_snapshot=run.snapshot


def sequential(lifetimes):
    """Review disjoint tracked intervals without posting any links."""
    result=[]
    for a,b in combinations(sorted(lifetimes),2):
        older,newer=sorted((a,b),key=lambda k:lifetimes[k]["opening"]["first"])
        end=lifetimes[older]["closing"]
        start=lifetimes[newer]["opening"]
        if end["camera"]==start["camera"] or end["reason"]!="LOST":
            continue
        gap=start["first"]-end["last"]
        if not 0<gap<=MAX_LINK_GAP:
            continue
        distance=looks(end,start)
        result.append({"from":older,"to":newer,"gap_s":gap,"outward":end["outward"],"inward":lifetimes[newer].get("first_inward_s",float("inf"))<=start["first"]+4,
                       "class_match":end["class"]==start["class"],"appearance_distance":distance,
                       "appearance_pass":distance is not None and distance<=.28,
                       "aisle_both":end["aisle"] and lifetimes[newer]["closing"]["aisle"]})
    return result


def regression(work,diagnostics):
    # Camera pairs were transcribed from the five previously sealed Work
    # continuity notes. They are lookup windows only, applied after replay.
    cameras={"M02":("top_left","bottom_left"),"M03":("top_left","bottom_left"),
             "M04":("bottom_left","top_left"),"M10":("bottom_right","bottom_left"),
             "M15":("bottom_right","bottom_left")}
    records=[row for row in run.read(work)["records"] if row["continuity"]=="extension"]
    if {r["id"] for r in records} != set(cameras):
        raise ValueError("Unexpected Work reference cohort")
    results=[]
    for row in records:
        boundary,continued=row["witness"]
        a,b=cameras[row["id"]]
        def local_tracks(cam,lo,hi):
            return [key for key,item in diagnostics.lifetimes.items() if item["opening"]["camera"]==cam
                    and item["opening"]["first"]<=hi and item["closing"]["last"]>=lo]
        old=local_tracks(a,row["first_s"],boundary)
        last=local_tracks(b,boundary,continued)
        pairs=[diagnostics.pairs[tuple(sorted((i,j)))] for i in old for j in last
               if tuple(sorted((i,j))) in diagnostics.pairs]
        best={stage for pair in pairs for stage in pair["stages"]}
        results.append({"case":row["id"],"source_window_tracks":len(old),"continuation_window_tracks":len(last),
                        "pairs":len(pairs),"furthest_gate":next((s for s in reversed(GATES) if s in best),None),
                        "max_paired_samples":max((p["best_samples"] for p in pairs),default=0),
                        "linked":any("linked" in p["stages"] for p in pairs)})
    return results


def audit(archive,reference,work,out,public):
    original=run.read(reference/"replay.json")
    original_hash=run.read(reference/"seal.json")["replay_sha256"]
    if run.digest(reference/"replay.json")!=original_hash:
        raise ValueError("Prior replay seal mismatch")
    if (out/"checkpoint.json").exists():
        raise ValueError("Use a fresh diagnostics output directory")
    recorder=Diagnostics()
    run.EventManager=lambda: recorder
    run.snapshot=recorder.capture_snapshot
    run.replay(archive,out,2,None)
    replicated=run.read(out/"replay.json")
    if replicated["manager"]!=original["manager"] or replicated["config"]!=original["config"]:
        raise ValueError("Diagnostics changed frozen engine decisions")
    if len(recorder.proposals)!=len(original["manager"]["ledger"]):
        raise ValueError("Incomplete proposal evidence")
    seq=sequential(recorder.lifetimes)
    feasible=[p for p in seq if p["outward"] and p["inward"] and p["appearance_pass"] and p["aisle_both"]]
    for entry in feasible:
        if any(p!=entry and (p["from"]==entry["from"] or p["to"]==entry["to"]) for p in feasible):
            entry["competing"]=True

    cross_current=Counter()
    for p in recorder.proposals:
        if p["other_current_tracks"]:
            cross_current[p["delta"]]+=1
    within=Counter(reversed_gate for pair in recorder.pairs.values() for reversed_gate in pair["stages"])
    geom=Counter((str(p["delta"]),str(p["geometry"]["directed_border"]),
                  str(p["geometry"]["connector_vector"])) for p in recorder.proposals)
    touches=[(a,b) for a,b in combinations(recorder.lifetimes.values(),2)
             if a["opening"]["camera"]!=b["opening"]["camera"]]
    life_overlap=sum(max(a["opening"]["first"],b["opening"]["first"])
                     <=min(a["closing"]["last"],b["closing"]["last"]) for a,b in touches)
    reference_results=regression(work,recorder)
    local={"proposals":recorder.proposals,"closures":recorder.closures,"lifetimes":recorder.lifetimes,
           "pairs":[{"tracks":[a,b], **{k:sorted(v) if isinstance(v,set) else v for k,v in p.items()}}
                    for (a,b),p in recorder.pairs.items()],
           "sequential":seq,"reference":reference_results}
    run.atomic_write(out/"diagnostics-local.json",local)
    coordinate_pairs=Counter(flag for flags in recorder.alignment_pairs.values() for flag in flags)
    summary={"coordinate_only_diagnostic":{"detection_width_height":list(SIZE),"gray_width_height":list(np.load(archive/"gray.npy",mmap_mode="r").shape[-2:][::-1]),"pair_ticks":dict(recorder.alignment_counts),"pairs":dict(coordinate_pairs),"changed_engine_decisions":False},
             "original_replay_sha256":original_hash,"frozen_manager_output_exact_match":True,
             "sampled_times":replicated["samples"],"work_reference_sha256":run.digest(work),
             "proposal_counts":dict(Counter(p["delta"] for p in recorder.proposals)),
             "proposal_geometry_counts":{"|".join(key):count for key,count in sorted(geom.items())},
             "proposal_origin_zone_by_sign":{str(s):dict(Counter(p["origin_zone"] for p in recorder.proposals
                                                         if p["delta"]==s)) for s in (1,-1)},
             "proposal_terminal_zone_by_sign":{str(s):dict(Counter(p["end_zone"] for p in recorder.proposals
                                                         if p["delta"]==s)) for s in (1,-1)},
             "proposals_with_unlinked_current_other_view":dict(cross_current),
             "unique_local_proposal_tracks":len({p["key"] for p in recorder.proposals}),
             "loss_wait_seconds":sorted({p["t"]-p["last_s"] for p in recorder.proposals if p["delta"]<0}),
             "terminal_reasons":dict(Counter(str(t["closing"]["reason"]) for t in recorder.lifetimes.values())),
             "max_group_size_at_proposal":max(len(p["members"]) for p in recorder.proposals),
             "all_cross_view_lifetime_pairs":len(touches),"lifetime_overlapping_pairs":life_overlap,
             "current_witness_pair_funnel":{k:within[k] for k in GATES},
             "current_witness_pair_tick_funnel":{k:recorder.observation_counts[k] for k in GATES},
             "orthogonal_blocker_pair_ticks_after_current_witness":dict(recorder.independent),
             "max_paired_speed_samples_after_appearance_gate":max(
                 (p["gated_samples"] for p in recorder.pairs.values()),default=0),
             "best_eligible_corr_after_appearance_gate":max(
                 (p["gated_corr"] for p in recorder.pairs.values() if p["gated_corr"] is not None),default=None),
             "sequential":{"lost_to_first_within_8s":len(seq),
                           "sources_with_multiple_targets":sum(n>1 for n in Counter(p["from"] for p in seq).values()),
                           "targets_with_multiple_sources":sum(n>1 for n in Counter(p["to"] for p in seq).values()),
                           "appearance_pass":sum(p["appearance_pass"] for p in seq),
                           "outward_inward":sum(p["outward"] and p["inward"] for p in seq),
                           "appearance_and_direction_and_aisle":len(feasible),
                           "competing_at_strict_diagnostic_screen":sum(p.get("competing",False) for p in feasible)},
             "known_work_windows":{"cases":len(reference_results),
                                   "continuation_window_with_any_track":sum(p["continuation_window_tracks"]>0 for p in reference_results),
                                   "cross_view_window_with_both_tracks":sum(p["source_window_tracks"]>0 and
                                              p["continuation_window_tracks"]>0 for p in reference_results),
                                   "linked":sum(p["linked"] for p in reference_results),
                                   "furthest_gate_counts":dict(Counter(str(p["furthest_gate"]) for p in reference_results))},
             "event_identity_ground_truth":None}
    run.atomic_write(public,summary)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","reference","work","out","public"):
        cli.add_argument(name,type=Path)
    audit(**vars(cli.parse_args()))
