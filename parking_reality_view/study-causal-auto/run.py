
"""Read frozen detections and gray frames. Write only local causal state and replay."""
import argparse
from collections import Counter, deque
from functools import partial
from hashlib import file_digest
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

from manager import EventManager, WAIT

HERE = Path(__file__).resolve().parent
for folder in ("study-aisle-integration", "study-aisle-count"):
    sys.path.insert(0, str(HERE.parent / folder))
from guard import StationaryVeto
from motion import Episode, Tracker, position
from replay import CAMS, END_S, motion_signature
from run_compare import validate
from zones import approach_vector, directed_border, probe


def read(path):
    return json.loads(path.read_bytes())


def atomic_write(path, data):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, allow_nan=False, separators=(",", ":"))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def gray_signature(img, row):
    x1, y1, x2, y2 = row[:4]
    h, w = img.shape
    dx, dy = .16 * (x2-x1), .16 * (y2-y1)
    x1, x2 = max(0,int(x1+dx)), min(w,int(x2-dx))
    y1, y2 = max(0,int(y1+dy)), min(h,int(y2-dy))
    crop = img[y1:y2,x1:x2]
    if min(crop.shape) < 4:
        return []
    distribution = np.bincount(crop.ravel() // 16, minlength=16)
    return (distribution / distribution.sum()).tolist()


def snapshot(cam, item, reason, mask, clock, get_gray):
    path = item["path"]
    first, origin = path[0]
    last, final = path[-1]
    beginning = [(t,row) for t,row in path if t <= first+4]
    ending = [(t,row) for t,row in path if t >= last-4]
    early = [probe(mask, position(row)) for _, row in beginning]
    late = [probe(mask, position(row)) for _, row in ending]
    aisle = item["aisle"]
    appearance = []
    # Use a few distinct past observations and recompute on resume.
    for when, row in ending[::-2][:4]:
        sig = gray_signature(get_gray(when, cam), row)
        if sig:
            appearance.append(sig)
    inward = early[0] != "P" and (
        directed_border(beginning, False) or ("E" in early[:3] and approach_vector(beginning, False) is not None)
    )
    outward = late[-1] != "P" and (
        directed_border(ending, True) or ("E" in late[-3:] and approach_vector(ending, True) is not None)
    )
    return {"camera":cam, "local_track":item["id"], "first":first, "last":last,
            "origin_zone":early[0], "zone":late[-1], "aisle":aisle,
            "inward":bool(inward), "outward":bool(outward),
            "reason":reason, "xy":position(final).tolist(), "start_xy":position(origin).tolist(),
            "width":final[2]-final[0], "start_width":origin[2]-origin[0],
            "class":int(final[5]), "appearance":np.mean(appearance,axis=0).tolist() if appearance else [],
            "speeds":{str(k):v for k,v in motion_signature(
                {"path":[(t,row) for t,row in path if t >= last-13]}, clock).items()}}


def tracker_state(tracker):
    return {
        "allocated":tracker.allocated,
        "active":{str(k):{"path":v.path,"origin_hint":v.origin_hint,"still_since":v.still_since,
                          "steady_box":v.steady_box.tolist(),"previous_box":v.previous_box.tolist(),
                          "born_using":v.born_using,"seen_aisle":v.seen_aisle}
                  for k,v in tracker.active.items()},
        "refs":[(t,boxes.tolist()) for t,boxes,_ in tracker.refs],
        "guard_snapshots":[(t,boxes.tolist()) for t,boxes in tracker.association_guard.snapshots],
        "rejected":tracker.association_guard.rejected,
    }


def restore_tracker(tracker, state, cam, get_gray):
    tracker.allocated = state["allocated"]
    for key, value in state["active"].items():
        key = int(key)
        for field in ("steady_box","previous_box"):
            value[field] = np.asarray(value[field], dtype=np.float32)
        tracker.active[key] = Episode(number=key, **value)
    tracker.refs = deque((t, np.array(boxes, dtype=np.float32).reshape((-1,6)), get_gray(t,cam))
                         for t,boxes in state["refs"])
    tracker.association_guard.snapshots = deque(
        (t,np.array(boxes,dtype=np.float32).reshape((-1,4))) for t,boxes in state["guard_snapshots"])
    tracker.association_guard.rejected = state["rejected"]


def replay(archive, out, fps, stop_after):
    cv2.setNumThreads(2)
    validate(archive)
    files = ("capture.json","detections.jsonl","gray.npy","replay-sealed.json",*(f"zones-{cam}.npy" for cam in CAMS))
    config = {"fps":fps,"wait_s":WAIT,"initial_count":18,"end_s":END_S,
              "input":{name:digest(archive/name) for name in files},
              "sources":{str(path.relative_to(HERE.parent)):digest(path) for path in (
                  Path(__file__), HERE/"manager.py", HERE/"protocol.json",
                  *(HERE.parent/f for f in ("study-aisle-count/motion.py","study-aisle-count/zones.py",
                                           "study-aisle-count/replay.py","study-aisle-integration/guard.py",
                                           "study-motion-association/association.py",
                                           "study-moving-count/flow.py","study-moving-count/tracks.py"))) }}
    frames = [json.loads(line) for line in (archive/"detections.jsonl").read_text(encoding="utf-8").splitlines()]
    gray = np.load(archive/"gray.npy", mmap_mode="r")
    expected = list(range(0,END_S*10+1,10//fps))
    by_tick = {row[0]:i for i,row in enumerate(frames)}
    native = [i for i in range(END_S*10+1) if i%5==0 or i%2==0]
    if list(by_tick) != native or len(frames) != len(gray):
        raise ValueError("Incomplete frame archive")
    cam_index = {cam:i for i,cam in enumerate(CAMS)}

    def get_gray(seconds, cam):
        return gray[by_tick[round(seconds*10)],cam_index[cam]]

    masks = {cam:np.load(archive/f"zones-{cam}.npy") for cam in CAMS}
    trackers = {cam:Tracker(fps, partial(probe,masks[cam]),association_guard=StationaryVeto()) for cam in CAMS}
    out.mkdir(exist_ok=True,parents=True)
    checkpoint = out/"checkpoint.json"
    restored = read(checkpoint) if checkpoint.exists() else None
    manager = EventManager()
    previous, speeds, resumes = -1, [], 0
    if restored is not None:
        if restored["config"] != config:
            raise ValueError("Checkpoint input or settings changed")
        previous, speeds, resumes = restored["last_tick"], restored["timings_ms"], restored["resumes"]+1
        if previous not in expected or restored["manager"]["last_tick"] != previous/10:
            raise ValueError("Checkpoint frame cursor is inconsistent")
        manager = EventManager(restored["manager"])
        for cam in CAMS:
            restore_tracker(trackers[cam],restored["trackers"][cam],cam,get_gray)

    def save(clock):
        atomic_write(checkpoint,{"config":config,"last_tick":clock,"counts":manager.counts(clock/10),
                                 "manager":manager.data,"timings_ms":speeds,"resumes":resumes,
                                 "trackers":{cam:tracker_state(tr) for cam,tr in trackers.items()}})

    for index,clock in enumerate(expected):
        if clock <= previous:
            continue
        t = clock/10
        started = perf_counter()
        updates = {}
        for cam, boxes in zip(CAMS,frames[by_tick[clock]][1],strict=True):
            tracker = trackers[cam]
            old = set(tracker.active)
            tracker.step(t,boxes,get_gray(t,cam))
            for key, tr in tracker.active.items():
                identity = f"{cam}:{key}"
                if tr.last == t or identity not in manager.data["tracks"]:
                    updates[identity] = snapshot(cam,{"id":key,"path":tr.path,"aisle":tr.seen_aisle},
                                                 None,masks[cam],t,get_gray)
            for ended in tracker.finished:
                key = f"{cam}:{ended['id']}"
                updates[key] = snapshot(cam,{**ended,"aisle":True},ended["reason"],masks[cam],t,get_gray)
            tracker.finished.clear()
            for key in old.difference(tracker.active):
                identity = f"{cam}:{key}"
                if identity not in updates and identity in manager.data["tracks"]:
                    updates[identity] = {**manager.data["tracks"][identity],"reason":"UNKNOWN"}
        manager.step(t,updates)
        speeds.append((perf_counter()-started)*1000)
        if index % 200 == 0 or t == stop_after or clock == expected[-1]:
            save(clock)
            print(f"{index+1}/{len(expected)} ({t:g}s), proposals={len(manager.data['ledger'])}",flush=True)
        if t == stop_after and clock != expected[-1]:
            return
    if len(speeds) != len(expected):
        raise ValueError("Replay did not reach the video end")
    output = out/"replay.json"
    atomic_write(output,{"config":config,"samples":len(speeds),"resumes":resumes,"last_tick":expected[-1],
                         "timing_ms":np.percentile(speeds,[50,95,99]).tolist(),
                         "processing_seconds":sum(speeds)/1000,
                         "states":dict(Counter(s["state"] for s in manager.data["states"])),
                         "manager":manager.data})
    atomic_write(out/"seal.json",{"replay_sha256":digest(output)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--fps",type=int,choices=[2,5],default=2)
    cli.add_argument("--stop-after",type=float,help="Write a checkpoint and stop at this video second")
    replay(**vars(cli.parse_args()))
