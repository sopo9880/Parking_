"""Run short-track diagnostic first, then score the sealed observations offline."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from behavior import replay
from pixels import CAMS

SEALED = "fe0929c8e938c591c9b1de095352f3134ce1315aa37abc64d1883235790b09e1"
OCCUPANCY_CANDIDATES = {
    "PARKING_COMPLETE": ("PARKING_CANDIDATE", "PARK_COMPLETE_CANDIDATE", "observed_park_arrivals"),
    "POSITION_LEFT": ("POSITION_LEFT_CANDIDATE", "PARK_POSITION_LEFT", "POSITION_LEFT"),
    "FOV_EXIT": (None, "FOV_EXIT_CANDIDATE", "FOV_EXIT"),
}


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def jsonlines(path):
    with path.open(encoding="utf-8") as stream:
        yield from (json.loads(line) for line in stream)


def seconds(value):
    minute, second = value.split(":")
    return int(minute) * 60 + int(second)


def scores(actual, prediction):
    actual, prediction = np.asarray(actual), np.asarray(prediction)
    residual = prediction[1:] - actual[1:]
    gt, pred = np.diff(actual), np.diff(prediction)
    changed = gt != 0
    correct_direction = np.sign(gt) == np.sign(pred)
    return {
        "n": len(residual), "mae": float(np.abs(residual).mean()),
        "rmse": float(np.sqrt((residual**2).mean())),
        "exact_fraction": float((residual == 0).mean()),
        "changed_n": int(changed.sum()), "unchanged_n": int((~changed).sum()),
        "correct_changed_direction": int(correct_direction[changed].sum()),
        "correct_increases": int(correct_direction[gt > 0].sum()),
        "correct_decreases": int(correct_direction[gt < 0].sum()),
        "correct_changed_magnitude": int((gt[changed] == pred[changed]).sum()),
        "exact_delta_fraction": float((gt == pred).mean()),
        "steady_false_changes": int((pred[~changed] != 0).sum()),
        "steady_false_change_fraction": float((pred[~changed] != 0).mean()),
        "max_abs": int(np.abs(residual).max()), "final_error": int(residual[-1]),
    }


def overlap_count(events, start, end):
    return sum(e["start"] <= end and e["end"] > start for e in events)


def same_window_proposals(events, detected, historical_engine):
    comparisons = []
    for event in events:
        kinds = OCCUPANCY_CANDIDATES.get(event["type"])
        if kinds is None:
            continue
        cam = event["camera"]
        start, end = event["start"], event["end"]
        # The human-free observations end at visual completion. Allow four
        # seconds to emit a candidate after completion. Report time overlap only.
        new, legacy, frozen = kinds
        short = [x for x in detected[cam] if x["type"] == new and start <= x["time_s"] <= end + 4]
        past = [x for x in historical_engine["r86"][cam] if x["event"] == legacy
                and start <= x["tick"] / 2 <= end + 4]
        windows = historical_engine["frozen"]
        incidents = 0
        for start_window, end_window, diag in windows[cam]:
            if start_window <= end + 4 and end_window > start:
                incidents += diag.get(frozen, 0)
        comparisons.append({
            "case": event["id"], "type": event["type"],
            "short_track_time_hits": len(short) if new else None,
            "r86_time_hits": len(past), "frozen_10hz_warm_interval_hits": incidents,
        })
    return comparisons


def run(args):
    seal_bytes = args.observations.read_bytes()
    if hashlib.sha256(seal_bytes).hexdigest() != SEALED:
        raise ValueError("Observation seal mismatch")
    sealed = json.loads(seal_bytes)
    args.public.mkdir(parents=True, exist_ok=True)
    args.local.mkdir(parents=True, exist_ok=True)

    begin = perf_counter()
    events, panel_counts, run_ms, coverage, journals = {}, {}, [], {}, {}
    for cam in CAMS:
        rows = list(jsonlines(args.appdata / f"ParkingRealityView82/full-v8m/{cam}.jsonl"))
        if [x["frame"] for x in rows] != list(range(2461)):
            raise ValueError(f"Incomplete replay for {cam}")
        candidate, movement, timing = replay(rows)
        events[cam] = candidate
        run_ms.extend(timing)
        np.save(args.local / f"contact-{cam}.npy", movement)
        coverage[cam] = {"active_contact_cells": int((movement > 0).sum()),
                         "repeated_contact_cells": int((movement >= 2).sum()),
                         "total_image_cells": int(movement.size),
                         "proposals": dict(Counter(e["type"] for e in candidate))}
        panel_counts[cam] = [len(x["direct"]) for x in rows]
    save(args.local / "short-track-events.json", events)
    duration = perf_counter() - begin

    # Historical records are read only after local proposals are emitted.
    with args.history.open(newline="", encoding="utf-8-sig") as stream:
        truth = list(csv.DictReader(stream))
    times = [seconds(row["timestamp"]) for row in truth]
    if times != list(range(0, 1231, 10)):
        raise ValueError("Expected complete 10-second historical series")
    unique = [int(x["ground_truth_unique_vehicle_count"]) for x in truth]
    occupied = [int(x["ground_truth_occupied_space_count"]) for x in truth]
    seed = sealed["initial_historical_count"]
    fixed = [seed] * len(truth)
    scope = [seed + sum(e["scope_delta"] for e in sealed["events"] if e["end"] <= t) for t in times]
    parking = [seed + sum(e["parking_delta"] for e in sealed["events"] if e["end"] <= t) for t in times]
    behavior_only = [e for e in sealed["events"] if e["type"] not in ("UNKNOWN", "OCCLUDED", "NONVEHICLE_MOTION")]
    interval_rows = [
        {"end_s": t, "unique_delta": unique[i] - unique[i-1], "occupied_delta": occupied[i] - occupied[i-1],
         "visual_local_count": overlap_count(behavior_only, t-10, t)}
        for i, t in enumerate(times) if i
    ]
    save(args.local / "historical_intervals.json", interval_rows)
    for cam in CAMS:
        journals[cam] = read(args.appdata / f"ParkingRealityView86/event-replay/{cam}-journal.json")["events"]

    frozen_windows = read(args.appdata / "ParkingHistoricalValidation/causal/10Hz-warm.json")["windows"]
    frozen = {cam: [] for cam in CAMS}
    for window in frozen_windows:
        end = window["end_tick_10hz"] / 10
        for diagnostic in window["local_event_diagnostics"]:
            evidence = diagnostic["emitted"] | {"observed_park_arrivals": diagnostic["observed_park_arrivals"]}
            frozen[diagnostic["camera"]].append((end - 10, end, evidence))
    panels = {}
    for i, cam in enumerate(CAMS, 1):
        human = [int(row[f"cctv{i}_count"]) for row in truth]
        r84 = read(args.appdata / f"ParkingRealityView84/replay/{cam}/count-stream.json")
        r86 = {x["tick"]: x["counts"] for x in jsonlines(args.appdata / f"ParkingRealityView86/event-replay/{cam}.jsonl")}
        panel_scores = {
            "yolov8m": scores(human, [panel_counts[cam][t * 2] for t in times]),
            "r84_E": scores(human, [sum(r84[str(t * 2)]["methods"]["E_map_display_only"]) for t in times]),
            "r86_E": scores(human, [r86[t * 2]["E_event"] for t in times]),
        }
        panels[cam] = panel_scores
    changed = [r for r in interval_rows if r["unique_delta"]]
    steady = [r for r in interval_rows if not r["unique_delta"]]
    metrics = {
        "observation_seal_sha256": SEALED,
        "review": sealed["review"], "observed_case_count": len(sealed["events"]),
        "case_types": dict(Counter(x["type"] for x in sealed["events"])),
        "historical_unique": {"fixed18": scores(unique, fixed), "work_scope_counter": scores(unique, scope)},
        "historical_occupied": {"fixed18": scores(occupied, fixed), "work_local_activity_proxy": scores(occupied, parking)},
        "visual_vehicle_activity_intervals": {
            "changed": sum(bool(r["visual_local_count"]) for r in changed), "changed_n": len(changed),
            "steady": sum(bool(r["visual_local_count"]) for r in steady), "steady_n": len(steady),
            "selected_activity_windows_not_exhaustive": True,
        },
        "panel_counts_after_t0": panels, "local_behavior_proposals": coverage,
        "evidence_window_comparison": same_window_proposals(sealed["events"], events, {"r86": journals, "frozen": frozen}),
        "candidate_replay": {"panel_frames": len(run_ms), "elapsed_s_including_detection_json_load": duration,
                             "p50_ms_tracking_only": float(np.percentile(run_ms, 50)),
                             "p95_ms_tracking_only": float(np.percentile(run_ms, 95)),
                             "p99_ms_tracking_only": float(np.percentile(run_ms, 99)),
                             "detector_rerun": False},
        "new_automatic_scope_delta": 0, "physical_scope_verified": False,
        "new_automatic_occupancy_count": None, "event_precision": None, "event_recall": None,
    }
    save(args.public / "metrics.json", metrics)
    # Keep frame-level sequences and original historical rows local.
    save(args.local / "private_count_series.json", {
        "seconds": times, "unique": unique, "occupied": occupied, "work_scope": scope, "work_parking_proxy": parking,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("observations", "appdata", "history", "local", "public"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
