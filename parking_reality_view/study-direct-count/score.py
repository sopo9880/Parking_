"""Verify the blind visual record before reading historical truth or model outputs."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from prepare import CAMS, TIMES

SEAL = "244b1d864aa60053bbec8a0cc2816100a835e9ab168c3b9fde6843a04bc57e00"


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def js(path):
    return json.loads(path.read_bytes())


def read_sealed(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != SEAL:
        raise ValueError("Visual file does not match the sealed digest")
    rows = json.loads(raw)["rows"]
    if [r["time_s"] for r in rows] != list(TIMES):
        raise ValueError("Incomplete visual sample sequence")
    if not all(row["panels"][cam]["visually_inspected"] for row in rows for cam in CAMS):
        raise ValueError("Missing visual panel review")
    return rows


def score(ref, point, *, skip_first=False):
    ref, point = np.asarray(ref), np.asarray(point)
    if ref.shape != point.shape:
        raise ValueError("Unequal sequence lengths")
    residual = point[int(skip_first):] - ref[int(skip_first):]
    delta, proposed = np.diff(ref), np.diff(point)
    change = delta != 0
    signed = np.sign(delta) == np.sign(proposed)
    return {
        "level_n": len(residual), "delta_n": len(delta),
        "mae": float(np.abs(residual).mean()),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "exact_n": int(sum(residual == 0)), "exact_fraction": float(np.mean(residual == 0)),
        "max_abs_error": int(max(abs(residual))), "bias": float(np.mean(residual)),
        "changed_n": int(sum(change)),
        "changed_direction_correct": int(sum(signed & change)),
        "changed_exact_delta": int(sum((delta == proposed) & change)),
        "increase_direction_correct": int(sum(signed & (delta > 0))),
        "increase_n": int(sum(delta > 0)),
        "decrease_direction_correct": int(sum(signed & (delta < 0))),
        "decrease_n": int(sum(delta < 0)),
        "all_direction_exact_n": int(sum(signed)),
        "all_delta_exact_n": int(sum(delta == proposed)),
        "steady_n": int(sum(~change)),
        "steady_false_changes": int(sum((proposed != 0) & ~change)),
    }


def count_pairs(rows, split):
    k = Counter()
    for row in rows:
        k.update(key for key, present in row[split].items() if present)
    return dict(k)


def load_detection(appdata, camera):
    count, moving = [], []
    src = appdata / "ParkingRealityView82" / "full-v8m" / f"{camera}.jsonl"
    with src.open(encoding="utf-8") as source:
        for index, line in enumerate(source):
            item = json.loads(line)
            if item["frame"] != index:
                raise ValueError(f"Disordered detection stream: {camera}")
            if index % 20 == 0:
                count.append(len(item["direct"]))
                moving.append(sum(x["motion"] == "MOVING" for x in item["F"]["observed"]))
    if len(count) != len(TIMES):
        raise ValueError(f"Archive missing sample for {camera}")
    return count, moving


def run(sealed, history, appdata, local, public, seed, recheck=None):
    rows = read_sealed(sealed)
    with history.open(encoding="utf-8-sig", newline="") as src:
        history_rows = list(csv.DictReader(src))
    if [sum(x * scale for x, scale in zip(map(int, r["timestamp"].split(":")), (60, 1))) for r in history_rows] != list(TIMES):
        raise ValueError("Unexpected historical timestamp grid")
    unique = np.array([int(r["ground_truth_unique_vehicle_count"]) for r in history_rows])
    occupied = np.array([int(r["ground_truth_occupied_space_count"]) for r in history_rows])
    visual_unique = [r["aggregate"]["visible_unique_point_assuming_remaining_unmatched_are_distinct"] for r in rows]
    visual_occupied = [r["aggregate"]["probable_unique_parked_proxy"] for r in rows]
    panel_sum = [r["aggregate"]["panel_visible_sum"] for r in rows]
    inferred = [seed + u - visual_unique[0] for u in visual_unique]
    visible_moving = np.array([r["aggregate"]["moving_point_assuming_remaining_unmatched_are_distinct"] for r in rows])
    history_gap = unique - occupied
    unique_delta, occupied_delta = np.diff(unique), np.diff(occupied)
    panels = {}
    supplement = js(recheck) if recheck else None
    for i, cam in enumerate(CAMS, 1):
        ref = [int(r[f"cctv{i}_count"]) for r in history_rows]
        judgments = [r["panels"][cam] for r in rows]
        point = [j["estimate_visible"] for j in judgments]
        lower = [j["confirmed_distinct_visible"] for j in judgments]
        upper = [j["possible_visible_upper"] for j in judgments]
        baseline, causal_moving = load_detection(appdata, cam)
        r84 = js(appdata / "ParkingRealityView84" / "replay" / cam / "count-stream.json")
        work_moving = [j["movement_evidence_at_sample"] for j in judgments]
        panels[cam] = {
            "direct_point": score(ref, point),
            "visual_confirmed_only": score(ref, lower),
            "yolov8m_960": score(ref, baseline),
            "r84_E": score(ref, [sum(r84[str(t * 2)]["methods"]["E_map_display_only"]) for t in TIMES]),
            "possible_range_contains_historical_n": int(sum(a <= b <= c for a, b, c in zip(lower, ref, upper))),
            "full_panel_count_certain_n": int(sum(a == b for a, b in zip(lower, upper))),
            "some_direct_visibility_n": int(sum(a > 0 for a in lower)),
            "visual_moving_observations": int(sum(work_moving)),
            "temporary_stop_observations": int(sum(j["temporary_stop_during_maneuver"] for j in judgments)),
            "causal_archived_moving_observations": int(sum(causal_moving)),
            "moving_count_agreement_with_offline_ai": score(work_moving, causal_moving),
        }
        if supplement:
            panel_trial = supplement["rows"][cam]
            if [x["time_s"] for x in panel_trial] != list(TIMES) or [x["base"] for x in panel_trial] != baseline:
                raise ValueError(f"Trial anchors do not match the baseline for {cam}")
            adds = [len(x["added"]) for x in panel_trial]
            panels[cam]["causal_crop_recheck"] = score(ref, [a + b for a, b in zip(baseline, adds)])
            panels[cam]["supplemental_vehicle_observations"] = sum(adds)
    groups = {
        "unique_change": unique_delta != 0,
        "occupancy_change": occupied_delta != 0,
        "neither_changes": (unique_delta == 0) & (occupied_delta == 0),
    }
    focus = {}
    for label, mask in groups.items():
        focus[label] = {
            "n": int(sum(mask)),
            "moving_vehicle_seen_at_either_endpoint": int(sum(mask & ((visible_moving[:-1] + visible_moving[1:]) > 0))),
            "direct_unique_exact_delta": int(sum(mask & (np.diff(visual_unique) == unique_delta))),
            "direct_occupied_exact_delta": int(sum(mask & (np.diff(visual_occupied) == occupied_delta))),
        }
    comparison = {
        "unique_without_seed": score(unique, visual_unique),
        "unique_without_seed_same_scored_rows": score(unique, visual_unique, skip_first=True),
        "unique_seeded_relative": score(unique, inferred, skip_first=True),
        "unique_fixed18_same_scored_rows": score(unique, [seed] * len(TIMES), skip_first=True),
        "raw_sum_vs_unique": score(unique, panel_sum),
        "occupied_visual_proxy": score(occupied, visual_occupied),
        "occupied_fixed18": score(occupied, [seed] * len(TIMES)),
        "historical_gap_vs_moving_proxy": score(history_gap, visible_moving),
    }
    metrics = {
        "seal": SEAL, "historical_rows": len(history_rows), "visually_reviewed_panel_frames": len(rows) * len(CAMS),
        "mode": "offline_work_visual_and_separate_causal_archived_2Hz_tracker",
        "physical_scope_count_verified_n": 0, "physical_occupied_count_verified_n": 0,
        "causal_direct_work_recount_performed": False,
        "confidence_interval_scope": "visible hypotheses only; contains no estimates for fully hidden objects",
        "matching_candidates_credited_at_timestamps": count_pairs(rows, "visually_supported_overlap_hypotheses"),
        "panel_comparison": panels,
        "aggregate_comparison": comparison,
        "historical_scope_audit": {
            "unique_change_n": int(sum(unique_delta != 0)),
            "occupied_change_n": int(sum(occupied_delta != 0)),
            "both_change_n": int(sum((unique_delta != 0) & (occupied_delta != 0))),
            "unique_minus_occupied_negative_n": int(sum(history_gap < 0)),
            "unique_minus_occupied_zero_n": int(sum(history_gap == 0)),
            "numeric_moving_equals_gap_n": int(sum(visible_moving == history_gap)),
            "moving_at_sample_n": int(sum(visible_moving > 0)),
            "moving_gap_zero_n": int(sum((visible_moving > 0) & (history_gap == 0))),
        },
        "interval_groups": focus,
        "crop_recheck_run": supplement["measurements"] if supplement else None,
    }
    save(public / "metrics.json", metrics)
    save(local / "historical-comparison-local.json", {
        "seconds": list(TIMES), "history_unique": unique.tolist(), "history_occupied": occupied.tolist(),
        "work_unique": visual_unique, "work_occupied": visual_occupied, "work_seeded_unique": inferred,
        "work_moving": visible_moving.tolist(),
        "change_intervals": [
            {"end_s": TIMES[i + 1], "unique_delta": int(unique_delta[i]), "occupied_delta": int(occupied_delta[i]),
             "work_unique_delta": visual_unique[i+1] - visual_unique[i],
             "work_occupied_delta": visual_occupied[i+1] - visual_occupied[i],
             "moving_at_endpoints": [int(visible_moving[i]), int(visible_moving[i+1])]}
            for i in range(len(unique_delta)) if unique_delta[i] or occupied_delta[i]
        ],
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("sealed", "history", "appdata", "local", "public"):
        p.add_argument(name, type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--recheck", type=Path)
    run(**vars(p.parse_args()))
