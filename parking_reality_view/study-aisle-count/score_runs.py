"""Evaluate already sealed Work and aisle tracks against both historical columns."""
import argparse
import csv
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "study-circumstantial-count"))
from counter import count_series, read_sealed, save
from evaluate import counted_metrics, DECISION_DIGEST as PRIOR_SHA

WORK_SHA = "094452ed53004e5b38d7a11a03a7ce479be14eb6e625c15a9d010a5fd9b17935"
DELTA = {"PAE": -1, "EAP": 1}
TARGETS = {"unique":"ground_truth_unique_vehicle_count", "occupied":"ground_truth_occupied_space_count"}


def run(work, automatic, auto_sha, prior, capture, history, out, public):
    visual = read_sealed(work, WORK_SHA)
    inferred = read_sealed(automatic, auto_sha)
    baseline = read_sealed(prior, PRIOR_SHA)
    import json
    hardware = json.loads(capture.read_bytes())
    if len(visual["records"]) != 17 or set(inferred["runs"]) != {
        f"{fps}fps_{mode}" for fps in (2,5) for mode in ("causal","fixed_map_retrospective")
    }:
        raise ValueError("Required experiments incomplete")

    seed = visual["seed"]
    work_events = [
        {"id":row["id"],"delta":DELTA[row["route"]], "decision_s":row["decided"],"action_s":row["end"]}
        for row in visual["records"] if row["route"] in DELTA and row["decided"] is not None
    ]
    events = {"A":[], "B":baseline["events"]["B"], "C":baseline["events"]["D"], "D":work_events}
    events.update({f"E_{key}": result["events"] for key,result in inferred["runs"].items()})
    events["D_no_uncertain_exit"] = [row for row in work_events if row["delta"] > 0]
    times = list(range(0,1231,10))
    predictions = {key:count_series(seed,rows,times) for key,rows in events.items()}
    predictions["D_retrospective_action"] = count_series(seed,work_events,times,retrospective=True)
    events["D_retrospective_action"] = work_events

    with history.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if [60*int(m)+int(s) for row in rows for m,s in [row["timestamp"].split(":")]] != times:
        raise ValueError("Historical timestamps differ from the pacing grid")
    references = {key:[int(row[column]) for row in rows] for key,column in TARGETS.items()}
    scores = {}
    for target, truth in references.items():
        results = {}
        for method, values in predictions.items():
            result = counted_metrics(truth,values)
            result.update({
                "exact_increases": sum(b-a == y-x and b>a for a,b,x,y in zip(truth,truth[1:],values,values[1:])),
                "exact_decreases": sum(b-a == y-x and b<a for a,b,x,y in zip(truth,truth[1:],values,values[1:])),
                "aligned_change_intervals": [times[i] for i in range(1,len(times))
                                             if truth[i] != truth[i-1] and truth[i]-truth[i-1] == values[i]-values[i-1]]
            })
            results[method] = result
        scores[target] = results
    save(out / "scoring-local.json", {"times":times,"references":references,"predictions":predictions,"events":events})
    calibration_index = times.index(inferred["calibration_seconds"])
    after_calibration = {
        target: {key: counted_metrics(truth[calibration_index:], values[calibration_index:])
                 for key, values in predictions.items()}
        for target, truth in references.items()
    }
    save(public / "metrics.json", {
        "seals": {"visual":WORK_SHA, "automatic":auto_sha, "prior":PRIOR_SHA,
                  "capture":sha256(capture.read_bytes()).hexdigest()},
        "historical_samples": len(times),
        "seed": seed, "visual_routes": dict(Counter(r["route"] for r in visual["records"])),
        "event_tallies": {key:{"plus":sum(r["delta"]>0 for r in vals),"minus":sum(r["delta"]<0 for r in vals)}
                          for key,vals in events.items()},
        "scores": scores, "scores_after_calibration": after_calibration,
        "zones": inferred["regions"],
        "calibration_seconds": inferred["calibration_seconds"],
        "calibration_compute_s": inferred["calibration_compute_s"],
        "performance": hardware,
        "automatic_runs": {key: {k:v for k,v in r.items() if k != "events"} for key,r in inferred["runs"].items()},
        "actual_facility_boundary_verified": False, "event_precision": None, "event_recall": None,
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("work","automatic","prior","capture","history","out","public"):
        p.add_argument(arg,type=Path)
    p.add_argument("--auto-sha",required=True)
    run(**vars(p.parse_args()))
