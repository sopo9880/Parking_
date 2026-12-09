"""Repeat the 64 synthetic cases with and without the pre-supplied target."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from runpy import run_path

import cv2

from run_compare import BASE, StationaryVeto, Tracker, digest, read, write
from association import run_target
seeded_score = run_path(str(BASE / "study-motion-association" / "evaluate.py"))["score"]
from prepare import closest
from synthetic import cases


def links_by_episode(clip, episodes):
    frame_index = {round(t, 4): i for i, (t,_,_) in enumerate(clip.frames)}
    mapped = {}
    for episode in episodes:
        positions = {}
        for t, candidate in episode["path"]:
            i = frame_index[round(t,4)]
            j = closest(candidate, clip.frames[i][1])
            if j is not None:
                positions[i] = j
        mapped[episode["id"]] = positions
    return mapped


def auto_metrics(clip, labels, visible, guard, scene):
    tracker = Tracker(clip.fps, association_guard=StationaryVeto() if guard else None)
    for time, boxes, gray in clip.frames:
        tracker.step(time, boxes, gray)
    tracker.finish(clip.frames[-1][0])
    matches = links_by_episode(clip, tracker.finished)
    expected = {i: row[0] for i,row in enumerate(labels) if 0 in row}
    discovered = {}
    for track_id, links in matches.items():
        correctly_linked = sorted(i for i,j in links.items() if expected.get(i) == j)
        if len(correctly_linked) >= 2:
            discovered[track_id] = correctly_linked
    observed = set().union(*map(set, discovered.values()))
    confirmed = [i for times in discovered.values() for i in times]
    wrongly_carried = 0
    stationary_wrong = 0
    for key, times in discovered.items():
        for i,j in matches[key].items():
            if i <= times[1] or expected.get(i) == j:
                continue
            wrongly_carried += 1
            stationary_wrong += int(scene != "crossing" and labels[i].get(1) == j)
    interrupted = 0
    if len(observed) >= 2:
        interrupted = sum(i in expected and i not in observed for i in range(min(observed), max(observed)+1))
    recovered = 0
    if scene == "occlusion_return":
        start = next(i for i,present in enumerate(visible) if not present)
        resume = next(i for i in range(start+1,len(visible)) if visible[i])
        recovered = int(any(any(start-max(1,round(clip.fps))<=i<start for i in samples)
                        and any(resume<=i<=resume+round(clip.fps) for i in samples)
                        for samples in discovered.values()))
    return {
        "cases": 1, "discoveries": int(bool(discovered)), "allocated_tracks": tracker.allocated,
        "ended_tracks": len(tracker.finished), "target_opportunities": len(expected),
        "correct_target_frames": len(observed),
        "best_single_id_frames": max(map(len, discovered.values()), default=0),
        "untracked_between_observations": interrupted,
        "target_id_fragments_beyond_first": max(0, len(discovered)-1),
        "duplicate_target_frames": len(confirmed)-len(observed),
        "known_rival_or_unknown_attachment_frames": wrongly_carried,
        "known_stationary_attachment_frames": stationary_wrong,
        "occlusion_tests": int(scene=="occlusion_return"), "same_id_recovered_within_1s": recovered,
    }


def run(out):
    cv2.setNumThreads(2)
    seeded = defaultdict(Counter)
    automatic = defaultdict(Counter)
    detail = []
    for scene,(clip, seeds, labels, visible) in cases():
        known = {i: row.get(0) for i,row in enumerate(labels) if i > max(seeds)}
        row = {"scene":scene,"fps":clip.fps,"clip":clip.name,"arms":{}}
        for arm, method in (("base","legacy"), ("guard","stationary_veto")):
            picks,_ = run_target(clip, seeds, method)
            seeded[arm].update(seeded_score(clip, picks, known, visible))
            auto = auto_metrics(clip, labels, visible, arm == "guard", scene)
            automatic[arm].update(auto)
            row["arms"][arm] = auto
        detail.append(row)
    reference = read(BASE / "reports/parking-motion-association/metrics.json")["groups"]["synthetic"]
    for arm, method in (("base","legacy"),("guard","stationary_veto")):
        if any(seeded[arm][k] != reference[method][k] for k in seeded[arm]):
            raise ValueError("0ce0608 seeded synthetic regression changed")
    write(out / "synthetic-seal.json", {"seeded": seeded, "automatic": automatic, "details": detail,
                                        "exact_0ce0608_synthetic_regression": True})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.out)
    print("Synthetic seal", digest(a.out / "synthetic-seal.json"))
