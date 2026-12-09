"""Score sealed field and synthetic replays; never pass historical labels to tracking."""
import argparse
import csv
import json
from pathlib import Path
from runpy import run_path
import sys

import numpy as np

from run_compare import BASE, CALIBRATION_S, MODES, digest, read, write
from prepare import FIELD, closest

sys.path.insert(0, str(BASE / "study-circumstantial-count"))
from counter import count_series

TARGETS = {"unique":"ground_truth_unique_vehicle_count", "occupied":"ground_truth_occupied_space_count"}
BASE_METRICS = BASE / "reports/parking-aisle-count/metrics.json"
FAILURE_TIMES = {"replay_bright_1":800., "replay_bright_2":826., "replay_distant":922.4}


def inspect_failures(archive, runs):
    fixtures = run_path(str(BASE / "study-motion-association" / "evaluate.py"))["field_targets"]
    results = {}
    for clip, _, known, _ in fixtures(archive):
        _, fps, camera, _, _ = next(row for row in FIELD if row[0] == clip.name)
        first = min(clip.frames[i][0] for i, expected in known.items() if expected is not None)
        prior_t = FAILURE_TIMES[clip.name]
        results[clip.name] = {}
        for mode in MODES:
            for arm in ("base","guard"):
                key = f"{fps}fps_{mode}_{arm}"
                run = runs[key]
                confirmed = set()
                bad_ids = set()
                linked_paths = []
                for track in run["tracks"][camera]:
                    path = dict(track["path"])
                    observed = {}
                    for i, actual in known.items():
                        t, boxes, _ = clip.frames[i]
                        if t in path:
                            j = closest(path[t], boxes)
                            if j is not None:
                                observed[i] = j
                    good = [i for i,j in observed.items() if known[i] == j]
                    if len(good) < 2:
                        continue
                    wrong = [i for i,j in observed.items() if i > good[1] and known[i] != j]
                    confirmed.update(good)
                    bad_ids.update(wrong)
                    linked_paths.append({"track": track["id"], "correct":len(good), "wrong":len(wrong),
                                         "termination":track["reason"],"first_s":track["first_s"],
                                         "last_s":track["last_s"],"observed":observed})
                lineage = {f"{camera}-{track['track']}" for track in linked_paths}
                contributions = [e for e in run["events"] if e["delta"] == 1 and e["id"].startswith(camera+"-")
                                 and first <= e["decision_s"] <= prior_t + 4]
                results[clip.name][key] = {
                    "normal_matched_frames":len(confirmed),
                    "normal_labeled_frames":sum(x is not None for x in known.values()),
                    "wrongly_linked_labeled_frames":len(bad_ids),
                    "matched_episodes":len(linked_paths),
                    "case_window_plus":len(contributions),
                    "same_track_lineage_plus":sum(e["id"] in lineage for e in contributions),
                    "paths_local":linked_paths, "events_local":contributions,
                }
    return results


def normal_parking_reference(runs):
    """Post-replay lineage audit for the visually reviewed first parking maneuver."""
    camera = "bottom_left"
    source = runs["5fps_fixed_map_retrospective_base"]
    event = next(item for item in source["events"]
                 if item["delta"] == 1 and item["id"].startswith(camera+"-")
                 and 258 <= item["decision_s"] <= 261)
    identity = int(event["id"].rsplit("-",1)[1])
    baseline = next(t for t in source["tracks"][camera] if t["id"] == identity)
    observations = {t:tuple(b[:4]) for t,b in baseline["path"]}
    candidate = runs["5fps_fixed_map_retrospective_guard"]
    observed_routes = {r["track"]:r["route"] for r in candidate["audit"] if r["camera"] == camera}
    nearby = []
    for track in candidate["tracks"][camera]:
        common = sum(observations.get(t) == tuple(box[:4]) for t,box in track["path"])
        if common >= 8:
            nearby.append({"overlapping_observations":common,"route":observed_routes[track["id"]],
                           "termination":track["reason"]})
    return {"baseline_route": event["route"], "guard_overlapping_tracks": nearby,
            "guard_count_same_maneuver_confirmed": False,
            "basis":"Work visual parking maneuver and matched cached detector boxes, post-replay only"}

def score(truth, values):
    ground = np.asarray(truth)
    output = np.asarray(values)
    errors = output[1:] - ground[1:]
    observed, pred = np.diff(ground), np.diff(output)
    changes = observed != 0
    signs = np.sign(observed) == np.sign(pred)
    exact = observed == pred
    return {
        "n": len(errors), "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt((errors**2).mean())), "exact_count_n": int((errors==0).sum()),
        "exact_count_fraction": float((errors==0).mean()),
        "change_n": int(changes.sum()),"correct_changed_direction": int((changes&signs).sum()),
        "correct_changed_delta": int((changes&exact).sum()),
        "correct_positive_delta": int((exact&(observed>0)).sum()),
        "correct_negative_delta": int((exact&(observed<0)).sum()),
        "steady_n": int((~changes).sum()),"steady_false_change": int((~changes&(pred!=0)).sum()),
        "cumulative_signed_error": int(errors.sum()),"cumulative_absolute_error": int(np.abs(errors).sum()),
        "maximum_absolute_error": int(np.abs(errors).max()), "last_count_error":int(errors[-1]),
    }


def public_failures(results):
    return {case:{key:{k:v for k,v in row.items() if k not in {"paths_local","events_local"}}
                  for key,row in runs.items()} for case,runs in results.items()}


def run(archive,out,history,public,field_sha,synthetic_sha):
    if digest(out/"field-seal.json") != field_sha or digest(out/"synthetic-seal.json") != synthetic_sha:
        raise ValueError("Sealed output checksum mismatch")
    field = read(out/"field-seal.json")
    synthetic = read(out/"synthetic-seal.json")
    runs = {}
    for key,checksum in field["outputs"].items():
        path = out/f"{key}.json"
        if digest(path) != checksum:
            raise ValueError("Replay modified after seal")
        runs[key] = read(path)
    fails = inspect_failures(archive,runs)
    times = list(range(0,1231,10))
    seed = field["initial_count"]
    counters = {tag:count_series(seed,data["events"],times) for tag,data in runs.items()}
    counters["fixed_18"] = [seed]*len(times)
    with history.open(encoding="utf-8-sig",newline="") as file:
        rows = list(csv.DictReader(file))
    stamps = [60 * int(m) + int(s) for row in rows for m,s in [row["timestamp"].split(":")]]
    if stamps != times:
        raise ValueError("Historical series timestamp mismatch")
    truths = {key:[int(row[col]) for row in rows] for key,col in TARGETS.items()}
    if truths["unique"][0] != seed:
        raise ValueError("Externally supplied initial count differs from historical metadata")
    batch_scores = {target:{tag:score(truth,path) for tag,path in counters.items()}
                    for target,truth in truths.items()}
    previous = read(BASE_METRICS)["scores"]
    for target in TARGETS:
        for name in runs:
            if name.endswith("_base"):
                prior_key = "E_"+name.removesuffix("_base")
                for m in ("mae","rmse"):
                    if not np.isclose(batch_scores[target][name][m],previous[target][prior_key][m],atol=1e-12,rtol=0):
                        raise ValueError("Sealed base score diverged from 71a472b")
    at_calibration = times.index(CALIBRATION_S)
    later_scores = {target:{key:score(truth[at_calibration:],y[at_calibration:]) for key,y in counters.items()}
                    for target,truth in truths.items()}
    synopsis = {key:{k:v for k,v in data.items() if k not in {"events","audit","tracks","rejected"}}
                for key,data in runs.items()}
    for key,data in runs.items():
        synopsis[key]["stationary_vetoes"] = sum(map(len,data["rejected"].values()))
    write(out/"scoring-local.json",{"times":times,"history":truths,"predictions":counters,
                                   "failures":fails,"events":{key:r["events"] for key,r in runs.items()}})
    write(public/"metrics.json",{
        "seals":{"field_sha256":field_sha,"synthetic_sha256":synthetic_sha,"input":field["frozen_input_files"]},
        "initial_count":seed,"historical_samples":len(times),"detector":read(archive/"capture.json"),
        "calibration_seconds":CALIBRATION_S,"anonymous_memory_s":field["anonymous_memory_s"],
        "scores":batch_scores,"scores_after_calibration":later_scores,
        "field_regressions":public_failures(fails),"runs":synopsis,"synthetic":synthetic,
        "normal_parking_reference":normal_parking_reference(runs),
        "field_full_sequence_identity_ground_truth":None, "physical_entry_exit_verification":None,
    })


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("archive","out","history","public"):
        p.add_argument(arg,type=Path)
    p.add_argument("--field-sha",required=True)
    p.add_argument("--synthetic-sha",required=True)
    run(**vars(p.parse_args()))
