"""Single frozen A/B batch on the complete archive and the causal 360-second start."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np
import psutil

from guard import BASE, MEMORY_S, StationaryVeto

sys.path.insert(0, str(BASE / "study-aisle-count"))
from motion import Tracker
from replay import CALIBRATION_S, CAMS, END_S, collate, write
from zones import probe

MODES = ("fixed_map_retrospective", "causal")
FROZEN = ("capture.json", "detections.jsonl", "gray.npy", "replay-sealed.json",
          *(f"zones-{cam}.npy" for cam in CAMS))
KEYS = ("events", "audit", "tracks", "positions_tested")
EXPECTED_DETECTOR = {"imgsz": 960, "batch": 3, "quantize": 16, "confidence": .25, "nms_iou": .60,
                     "weights_sha256": "5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5"}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def validate(archive):
    capture = read(archive / "capture.json")
    if any(capture.get(key) != value for key, value in EXPECTED_DETECTOR.items()):
        raise ValueError("Changed detector archive")
    if read(archive / "replay-sealed.json")["calibration_seconds"] != CALIBRATION_S:
        raise ValueError("Changed calibration protocol")


def worker(archive, out, fps, mode, arm):
    cv2.setNumThreads(2)
    gray = np.load(archive / "gray.npy", mmap_mode="r")
    with (archive / "detections.jsonl").open(encoding="utf-8") as f:
        frames = [json.loads(line) for line in f]
    ticks = [i for i in range(END_S * 10 + 1) if i % 5 == 0 or i % 2 == 0]
    if [f[0] for f in frames] != ticks or len(frames) != len(gray):
        raise ValueError("Incomplete original video archive")
    masks = {cam: np.load(archive / f"zones-{cam}.npy") for cam in CAMS}
    guards = {cam: StationaryVeto() if arm == "guard" else None for cam in CAMS}
    trackers = {cam: Tracker(fps, lambda p, camera=cam: probe(masks[camera], p),
                             association_guard=guards[cam]) for cam in CAMS}
    mem = psutil.Process()
    rss_before = mem.memory_info().rss
    started = perf_counter()
    timing = []
    for i, (clock, frameset) in enumerate(frames):
        if clock % (10 // fps) or (mode == "causal" and clock < CALIBRATION_S * 10):
            continue
        t0 = perf_counter()
        for cam, boxes, pixels in zip(CAMS, frameset, gray[i], strict=True):
            trackers[cam].step(clock / 10, boxes, pixels)
        timing.append((perf_counter() - t0) * 1000)
    for tracker in trackers.values():
        tracker.finish(END_S)
    tracks = {cam: tracker.finished for cam, tracker in trackers.items()}
    events, audit = collate(tracks, masks)
    mem_after = mem.memory_info()
    resume = sum(b[0] - a[0] >= max(.95, 2.5/fps) for group in tracks.values() for e in group
                 for a, b in zip(e["path"][:-1], e["path"][1:], strict=True))
    results = {
        "events": events, "audit": audit, "tracks": tracks,
        "rejected": {cam: guard.rejected for cam, guard in guards.items() if guard is not None},
        "positions_tested": len(timing),
        "allocated": {cam: tr.allocated for cam, tr in trackers.items()},
        "aisle_tracks": {cam: len(tr.finished) for cam, tr in trackers.items()},
        "outcomes": dict(Counter(x["reason"] for group in tracks.values() for x in group)),
        "routes": dict(Counter(e["route"] for e in audit)),
        "gap_resumes_proxy": resume,
        "inc_dec": {"plus": sum(e["delta"]>0 for e in events), "minus": sum(e["delta"]<0 for e in events)},
        "wall_s": perf_counter() - started, "tick_p50_p95_p99_ms": np.percentile(timing, [50,95,99]).tolist(),
        "memory_mib": {"initial_rss": rss_before / 2**20, "final_rss": mem_after.rss / 2**20,
                       "process_peak_rss": getattr(mem_after, "peak_wset", mem_after.rss) / 2**20},
    }
    prior_match = None
    if arm == "base":
        original = read(archive / f"{fps}fps_{mode}.json")
        normalized = {**results, "tracks": json.loads(json.dumps(results["tracks"]))}
        prior_match = all(original[key] == normalized[key] for key in KEYS)
        if not prior_match:
            write(out / f"baseline-diagnostic-{fps}-{mode}.json", results)
            mismatches = [key for key in KEYS if original[key] != normalized[key]]
            raise ValueError(f"{fps} FPS {mode} changed from 71a472b baseline: {mismatches}")
    results["exact_71a472b_baseline"] = prior_match
    name = f"{fps}fps_{mode}_{arm}"
    write(out / f"{name}.json", results)
    print(name, results["aisle_tracks"], results["inc_dec"], f"{results['wall_s']:.2f}s", flush=True)


def batch(archive, out):
    out.mkdir(parents=True, exist_ok=True)
    validate(archive)
    provenance = {name: digest(archive / name) for name in FROZEN}
    started = perf_counter()
    runs = {}
    for fps in (2,5):
        for mode in MODES:
            for arm in ("base","guard"):
                subprocess.run([sys.executable, __file__, str(archive), str(out), "--worker",
                                str(fps), mode, arm], check=True)
                key = f"{fps}fps_{mode}_{arm}"
                runs[key] = digest(out / f"{key}.json")
    write(out / "field-seal.json", {
        "strategy": "apply frozen stationary veto to legacy association only",
        "anonymous_memory_s": MEMORY_S, "initial_count": 18, "frozen_input_files": provenance,
        "outputs": runs, "batch_wall_s": perf_counter()-started,
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--worker", nargs=3)
    a = p.parse_args()
    if a.worker:
        fps, mode, arm = a.worker
        worker(a.archive, a.out, int(fps), mode, arm)
    else:
        batch(a.archive, a.out)
