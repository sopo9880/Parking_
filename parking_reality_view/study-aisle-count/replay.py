"""Freeze a 360 s calibration map and compare causal 2 Hz and 5 Hz aisle replays."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from motion import Tracker, position
from zones import DIMS, approach_vector, directed_border, learn, probe, stationary_footprints

CAMS = ("top_left", "bottom_left", "bottom_right")
CALIBRATION_S = 360
FOLLOW_UP_S = 20
END_S = 1230
ROUTE_DELTA = {"PAE": -1, "EAP": 1}


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def calibrate(frames, gray, out):
    trackers = [Tracker(2) for _ in CAMS]
    prev = None
    stops = [np.zeros(DIMS, np.uint16) for _ in CAMS]
    snapshots = 0
    for i, (clock, boxes) in enumerate(frames):
        if clock > CALIBRATION_S * 10:
            break
        if clock % 5:
            continue
        for cam in range(len(CAMS)):
            trackers[cam].step(clock / 10, boxes[cam], gray[i, cam])
        if clock % 20 == 0:
            if prev is not None:
                for cam in range(len(CAMS)):
                    stops[cam] += stationary_footprints(prev[cam], boxes[cam])
                snapshots += 1
            prev = boxes
    masks, stats = {}, {}
    for camera, tracker, parked in zip(CAMS, trackers, stops, strict=True):
        tracker.finish(CALIBRATION_S)
        masks[camera], stats[camera] = learn(parked, snapshots, tracker.finished)
        np.save(out / f"zones-{camera}.npy", masks[camera])
    return masks, stats


def classify(track, mask):
    path = track["path"]
    states = [probe(mask, position(row)) for _, row in path]
    aisle = [t for (t, _), state in zip(path, states, strict=True) if state == "A"]
    if len(aisle) < 2 or aisle[-1] - aisle[0] < .45:
        return "UAU", "INSUFFICIENT_AISLE_WITNESSES", None
    early = [state for (t,_), state in zip(path, states, strict=True) if t <= aisle[0] + .25]
    late = [state for (t,_), state in zip(path, states, strict=True) if t >= aisle[-1] - .25]
    begin = "U"
    if states[0] == "P":
        begin = "P"
    elif "E" in early and (directed_border(path, False) or
                            (states[0] == "E" and aisle[0]-path[0][0] <= 4 and approach_vector(path, False) is not None)):
        begin = "E"
    terminal = "U"
    if states[-1] == "P" and track["reason"] == "STILL":
        terminal = "P"
    elif "E" in late and track["reason"] == "LOST" and (
            directed_border(path, True) or
            (states[-1] == "E" and path[-1][0]-aisle[-1] <= 4 and approach_vector(path, True) is not None)):
        terminal = "E"
    route = begin + "A" + terminal
    if route not in ROUTE_DELTA:
        return route, "NO_COUNT_TRANSITION", None
    due = max(track["decision_s"], track["last_s"] + FOLLOW_UP_S) if terminal == "E" else track["decision_s"]
    if due > END_S:
        return route, "FOLLOW_UP_CENSORED", None
    return route, "PENDING", due


def motion_signature(track, cutoff):
    path = [(t, row) for t, row in track["path"] if t <= cutoff]
    bins = {}
    for (a, box), (b, other) in zip(path[:-1], path[1:], strict=True):
        if not .19 <= b - a <= 1.01:
            continue
        wide = max(14, box[2] - box[0], other[2] - other[0])
        speed = np.linalg.norm(position(box) - position(other)) / (wide * (b - a))
        bins.setdefault(round(b * 2), []).append(speed)
    return {t: float(np.median(v)) for t, v in bins.items()}


def strong_sync(one, two, cutoff):
    if abs(one["first_s"] - two["first_s"]) > 12:
        return False
    a, b = motion_signature(one, cutoff), motion_signature(two, cutoff)
    for lag in (-2, -1, 0, 1, 2):
        matched = [(a[t], b[t+lag]) for t in a if t+lag in b]
        if len(matched) < 8:
            continue
        x, y = np.array(matched).T
        event = (x > .20) & (y > .20)
        if event.sum() >= 4 and min(x.std(), y.std()) >= .08 and np.corrcoef(x, y)[0,1] >= .87:
            return True
    return False


def collate(tracks, masks):
    audit, waiting = [], []
    for camera, pool in tracks.items():
        for track in pool:
            route, reason, due = classify(track, masks[camera])
            item = {"camera": camera, "track": track["id"], "route": route,
                    "reason": reason, "first_s": track["first_s"], "last_s": track["last_s"], "due_s": due}
            audit.append(item)
            if due is not None:
                waiting.append((due, camera, track["id"], track, item))
    events, decisions = [], []
    for due, camera, identity, track, item in sorted(waiting):
        delta = ROUTE_DELTA[item["route"]]
        same_sign = [other for other in decisions
                     if other["camera"] != camera and other["event"]["delta"] == delta
                     and abs(other["event"]["decision_s"] - due) <= 15]
        possible = [other for other in same_sign if strong_sync(track, other["track"], due)]
        reverse_or_continue = []
        if delta < 0:
            for other_cam, pool in tracks.items():
                for other in pool:
                    if other_cam == camera and other["id"] == identity:
                        continue
                    if not track["last_s"] - 2 <= other["first_s"] <= due - 1:
                        continue
                    if other_cam == camera:
                        near = np.linalg.norm(position(other["path"][0][1]) - position(track["path"][-1][1]))
                        if near <= 38:
                            reverse_or_continue.append(other)
                    elif strong_sync(track, other, due):
                        reverse_or_continue.append(other)
        if possible or reverse_or_continue:
            item["reason"] = "SHARED_MOTION_CANDIDATE_HELD" if possible else "POSSIBLE_CONTINUATION"
            continue
        item["reason"] = "SCOPE_ESTIMATE"
        event = {"id": f"{camera}-{identity}", "delta": delta, "decision_s": due,
                 "action_s": track["last_s"], "route": item["route"]}
        events.append(event)
        decisions.append({"camera": camera, "track": track, "event": event})
    return events, audit


def run(archive, out, fps):
    cv.setNumThreads(2)
    gray = np.load(archive / "gray.npy", mmap_mode="r")
    with (archive / "detections.jsonl").open(encoding="utf-8") as f:
        frames = [json.loads(line) for line in f]
    ticks = [i for i in range(END_S * 10 + 1) if i % 5 == 0 or i % 2 == 0]
    if [f[0] for f in frames] != ticks or len(frames) != len(gray):
        raise ValueError("Incomplete source archive")
    out.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    masks, map_stats = calibrate(frames, gray, out)
    map_s = perf_counter() - start
    results = {}
    for rate in fps:
        for mode in ("causal", "fixed_map_retrospective") if rate in (2,5) else ("causal",):
            run_start = perf_counter()
            trackers = [Tracker(rate, lambda p, cam=cam: probe(masks[cam], p)) for cam in CAMS]
            counts = []
            for i, (clock, frameset) in enumerate(frames):
                if clock % (10 // rate) or (mode == "causal" and clock < CALIBRATION_S * 10):
                    continue
                t0 = perf_counter()
                for cam, tracker in enumerate(trackers):
                    tracker.step(clock / 10, frameset[cam], gray[i, cam])
                counts.append(1000 * (perf_counter() - t0))
            for tracker in trackers:
                tracker.finish(END_S)
            tracks = {cam: tracker.finished for cam, tracker in zip(CAMS, trackers, strict=True)}
            events, audit = collate(tracks, masks)
            key = f"{rate}fps_{mode}"
            results[key] = {
                "events": events, "audit": audit, "tracks": tracks,
                "positions_tested": len(counts),
                "routes": dict(Counter(item["route"] for item in audit)),
                "outcomes": dict(Counter(item["reason"] for item in audit)),
                "path_sources": dict(Counter(t["birth"] for camera in tracks.values() for t in camera)),
                "replay_s": perf_counter() - run_start,
                "tick_p50_p95_p99_ms": np.percentile(counts,[50,95,99]).tolist(),
            }
            print(key, len(audit), len(events), round(results[key]["replay_s"],1), flush=True)
            write(out / f"{key}.json", results[key])
    write(out / "replay-sealed.json", {"calibration_seconds": CALIBRATION_S, "calibration_compute_s": map_s,
                "regions": map_stats, "runs": {key: {k: v for k,v in result.items() if k not in {"audit","tracks"}}
                                            for key, result in results.items()}})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--fps", nargs="+", type=int, choices=[2,5], default=[2,5])
    run(**vars(p.parse_args()))
