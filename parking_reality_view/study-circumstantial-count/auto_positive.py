"""Experimental positive-only transfer of the D parking hypothesis from motion streams."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from counter import save

WIDTH, HEIGHT = 864, 486
EDGE_FRACTION = .035
EARLY_WINDOW_S = 4
MIN_INWARD_BOX_WIDTHS = .5
MIN_MOVING_OBSERVATIONS = 3
PARKING_DWELL_S = 12


def first_views_move_inward(path, start_s):
    initial = path[0]["box"]
    early = [point for point in path if point["time_s"] <= start_s + EARLY_WINDOW_S
             and point["state"] == "MOVING"]
    if len(early) < MIN_MOVING_OBSERVATIONS:
        return False
    last = early[-1]["box"]
    dx = (last[0] + last[2] - initial[0] - initial[2]) / 2
    dy = last[3] - initial[3]
    step = max(14, initial[2] - initial[0]) * MIN_INWARD_BOX_WIDTHS
    return (
        (initial[0] <= WIDTH * EDGE_FRACTION and dx >= step)
        or (initial[2] >= WIDTH * (1 - EDGE_FRACTION) and dx <= -step)
        or (initial[1] <= HEIGHT * EDGE_FRACTION and dy >= step)
        or (initial[3] >= HEIGHT * (1 - EDGE_FRACTION) and dy <= -step)
    )


def evaluate_track(track):
    if track["outcome"] != "PARKED_CANDIDATE":
        return "no_parking_transition", None
    if not track["starts_at_fov_edge"]:
        return "no_edge_origin_evidence", None
    decision = track["decision_s"]
    start = track["start_s"]
    path = [point for point in track["path"] if point["time_s"] <= decision]
    if decision < start + EARLY_WINDOW_S or not path or not first_views_move_inward(path, start):
        return "inward_motion_unsupported", None
    pause = next((p["time_s"] for p in reversed(path) if p["state"] != "PAUSED"), None)
    stable = [p for p in path if p["state"] == "PAUSED" and (pause is None or p["time_s"] > pause)]
    if not stable or decision - stable[0]["time_s"] < PARKING_DWELL_S:
        return "persistence_unsupported", None
    return "parking_after_new_edge_observation", stable[0]["time_s"]


def transfer(archive):
    if archive["footage_ticks"] != 2461 or archive["settings"]["native_panel_size"] != [WIDTH, HEIGHT]:
        raise ValueError("Expected complete 2 Hz moving-track archive at the original panel size")
    ranked = sorted((track["decision_s"], cam, track["id"], track)
                    for cam, tracks in archive["tracks"].items() for track in tracks)
    relationships = sorted((pair["first_s"], tuple(map(tuple, pair["local_tracks"])))
                           for pair in archive["cross_camera_candidates"])
    outcomes = Counter()
    accepted = set()
    decisions = []
    audit = []
    for decision, cam, identity, track in ranked:
        label, action = evaluate_track(track)
        key = (cam, identity)
        if action is not None:
            linked = {other for when, pair in relationships if when <= decision and key in pair
                      for other in pair if other != key}
            if linked & accepted or len(linked) > 1:
                label = "prior_cross_camera_candidate_or_conflict"
            else:
                accepted.add(key)
                decisions.append({"id": f"{cam}-{identity}", "delta": 1, "action_s": action,
                                  "decision_s": decision})
        outcomes[label] += 1
        audit.append({"camera": cam, "local_id": identity, "decision_s": decision, "reason": label})
    return {"events": decisions, "screened_outcomes": dict(outcomes), "audit": audit,
            "exit_policy": "unverified parked origin and external-facing continuation from motion-only archive"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("flow", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    out = {}
    for label, path in (("motion_gate", a.base), ("flow_guard", a.flow)):
        raw = path.read_bytes()
        out[label] = {**transfer(json.loads(raw)), "archive_sha256": sha256(raw).hexdigest()}
    save(a.output, out)
