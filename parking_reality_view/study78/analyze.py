"""Analyze four preregistered methods and validate a development selection."""
import argparse
import html
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from collect import LABELS, VIEWS, WINDOWS, sha256, write_json
from depth_compare import color_depth, read_image
from geometry import (angle, fit_depth, geometry, jaccard, rank_agreement, summarize,
                      top_view_transform, useful_lines)
from reconstruct import caption, image_write, progress

COLORS = np.uint8([(29, 30, 35), (85, 199, 116), (187, 130, 78), (221, 164, 216),
                   (193, 162, 89), (79, 93, 210), (190, 190, 190)])
LIMITS = {"disparity_holdout_inliers": .64, "disparity_support_hull": .09,
          "cross_model_gradient_deg": 18, "cross_window_gradient_deg": 15,
          "cross_window_floor_iou": .68, "cross_window_horizon_px": 20,
          "min_common_witness_fraction": .25}


def mask_overlay(frame, mask, color):
    out = frame.copy()
    out[mask] = (.45 * frame[mask] + .55 * np.asarray(color)).astype(np.uint8)
    return out


def describe_fit(fit):
    return fit.report if fit else None


def plane_ready(fit):
    return bool(fit and fit.report["holdout_inlier_fraction"] >= LIMITS["disparity_holdout_inliers"] and
                fit.report["support_hull_fraction"] >= LIMITS["disparity_support_hull"])


def preview_message(text):
    image = np.full((480, 480, 3), (27, 30, 35), dtype=np.uint8)
    cv.putText(image, "UNKNOWN", (118, 210), cv.FONT_HERSHEY_SIMPLEX, 1.24, (231, 231, 236), 2, cv.LINE_AA)
    cv.putText(image, text, (20, 247), cv.FONT_HERSHEY_SIMPLEX, .47, (178, 185, 197), 1, cv.LINE_AA)
    return image


def detected_markings(background, support):
    # High-contrast, elongated floor strokes are proposals. Stains and ramp markings remain possible.
    gray = cv.cvtColor(background, cv.COLOR_BGR2GRAY)
    segments = useful_lines(background, support)
    proposals = []
    for segment in segments:
        x, y = segment.T
        dx, dy = segment[1] - segment[0]
        length = np.hypot(dx, dy)
        centers = np.linspace(segment[0], segment[1], 15)
        normal = np.array([-dy, dx]) / length
        values = []
        for offset in (-5, -2, 0, 2, 5):
            px, py = np.rint(centers + offset * normal).astype(int).T
            values.append(gray[py.clip(0, gray.shape[0] - 1), px.clip(0, gray.shape[1] - 1)].astype(float))
        central = np.maximum.reduce(values[1:4])
        if min(np.median(central - values[0]), np.median(central - values[4])) >= 12:
            proposals.append(segment)
    return proposals


def serialize_scalar(value):
    return None if value is None else float(value)


def process_views(source, target):
    with np.load(source / "observations.npz", allow_pickle=False) as npz:
        observed = {key: npz[key] for key in npz.files}
    image = read_image(source / "raw.png")
    summary = summarize(observed)
    split = [summarize({key: value[idx::2] for key, value in observed.items()}) for idx in (0, 1)]
    static, support, visible = (summary[key] for key in ("static", "floor", "witnessed"))
    w, h = image.shape[1::-1]
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    prior = (y >= .44 * h) & (x >= .08 * w) & (x <= .92 * w)
    v2, da3 = (summary["depths"][key] for key in ("near_v2", "near_da3"))
    a = fit_depth(v2, visible & prior, visible)
    a_da3 = fit_depth(da3, visible & prior, visible)
    d_v2 = fit_depth(v2, support, visible)
    d_da3 = fit_depth(da3, support, visible)
    grad_agreement = angle(d_v2.parameters[:2], d_da3.parameters[:2]) if d_v2 and d_da3 else None
    d_ready = (plane_ready(d_v2) and plane_ready(d_da3) and grad_agreement is not None and
               grad_agreement <= LIMITS["cross_model_gradient_deg"])
    d_mask = support & d_v2.inliers & d_da3.inliers if d_v2 and d_da3 else np.zeros_like(support)
    b, horizon = geometry(split[0]["static"], split[1]["static"],
                          prior & split[0]["witnessed"], prior & split[1]["witnessed"])
    projection = top_view_transform(horizon, d_mask) if horizon is not None and d_ready else None
    lines = detected_markings(static, support)
    line_image = static.copy()
    for segment in lines:
        start, end = np.rint(segment).astype(int)
        cv.line(line_image, start, end, (45, 210, 245), 2, cv.LINE_AA)
    index = len(observed["rgb"]) // 2
    vehicle_color = COLORS[observed["semantic"][index]]
    motion = observed["vehicle_motion"][index]
    for i, color in enumerate(((215, 119, 68), (65, 138, 246), (112, 112, 177)), start=1):
        vehicle_color[motion == i] = color
    vehicle_color[summary["glare_per_sample"][index]] = (245, 235, 88)
    img_a = mask_overlay(image, a.inliers, (170, 156, 58)) if a else image.copy()
    img_c = mask_overlay(image, support, COLORS[1])
    img_d = mask_overlay(image, d_mask, (214, 220, 53))
    depth_v2 = color_depth(v2, visible & np.isfinite(v2))
    depth_da3 = color_depth(da3, visible & np.isfinite(da3))
    overview = np.vstack([
        np.hstack([caption(image, "Rectified CCTV observation"), caption(static, "Vehicle-masked temporal mosaic"),
                   caption(COLORS[summary["structure"]], "Floor / wall / column / ceiling evidence")]),
        np.hstack([caption(depth_v2, "V2 relative inverse depth"), caption(depth_da3, "DA3 relative inverse depth"),
                   caption(vehicle_color, "Vehicle motion candidates / suspected glare")]),
        np.hstack([caption(img_a, "A | disparity plane inliers"), caption(img_c, "C | semantic floor evidence"),
                   caption(img_d, "D | semantic + dual-depth inliers")]),
    ])
    target.mkdir(parents=True, exist_ok=False)
    for file, img in {
        "original.png": image, "static-background.png": static, "structure-labels.png": COLORS[summary["structure"]],
        "floor-mask.png": support.astype(np.uint8) * 255, "floor-fused-mask.png": d_mask.astype(np.uint8) * 255,
        "unknown-appearance.png": (~visible).astype(np.uint8) * 255, "line-proposals.png": line_image,
        "depth-v2.png": depth_v2, "depth-da3.png": depth_da3, "foreground-glare.png": vehicle_color,
        "comparison.png": overview,
    }.items():
        image_write(target / file, img)
    image_write(target / "top-view.png", preview_message("View withheld until temporal geometry is verified"))
    arrays = {"visible": visible, "semantic_floor": support, "fused_floor": d_mask,
              "depth_v2": v2, "inverse_da3": da3, "labels": summary["structure"],
              "background_source_index": summary["background_source_index"]}
    if projection is not None:
        arrays["candidate_transform"], arrays["candidate_coverage"] = projection
    np.savez_compressed(target / "reconstruction.npz", **arrays)
    both = visible & np.isfinite(v2) & np.isfinite(da3)
    intersection = split[0]["witnessed"] & split[1]["witnessed"]
    structures = {key: float((summary["structure"] == LABELS.index(key)).mean())
                  for key in ("floor", "wall", "column", "ceiling")}
    focus = cv.Laplacian(cv.cvtColor(image, cv.COLOR_BGR2GRAY), cv.CV_64F).var()
    metrics = {
        "observed_samples": len(observed["rgb"]),
        "A": {"V2": describe_fit(a), "DA3": describe_fit(a_da3)},
        "B": b,
        "C": {"floor_fraction": float(support.mean()),
              "half_sample_iou_common_visible": jaccard(split[0]["floor"] & intersection,
                                                       split[1]["floor"] & intersection)},
        "D": {"V2": describe_fit(d_v2), "DA3": describe_fit(d_da3),
              "accepted_disparity_candidate": bool(d_ready),
              "cross_model_gradient_deg": grad_agreement,
              "floor_candidate_fraction": float(d_mask.mean()),
              "affine_topview_candidate": projection is not None},
        "image_quality": {"representative_laplacian_variance": float(focus),
                          "mean_dark_pixel_fraction": float(summary["dark"].mean()),
                          "mean_highlight_clipped_fraction": float(summary["saturated"].mean()),
                          "suspected_glare_recurrent_fraction": float(summary["glare"].mean()),
                          "mean_foreground_or_boundary_fraction": float(summary["foreground"].mean())},
        "foreground_motion_fraction": {key: float((observed["vehicle_motion"] == i).mean())
                                       for i, key in enumerate(("stationary_candidate", "moving_candidate",
                                                                "unknown_motion"), start=1)},
        "depth_rank_agreement_common_visible": rank_agreement(v2, da3, both),
        "image_visible_fraction": float(visible.mean()),
        "semantic_coverage_of_visible": float(support.sum() / max(visible.sum(), 1)),
        "appearance_unknown_fraction": float((~visible).mean()),
        "unlabelled_structure_fraction": float((summary["structure"] == 0).mean()),
        "semantic_evidence_pixel_fractions": structures,
        "pixels_floor_seen_after_initial_view": int((support & ~summary["floor_hits"][0]).sum()),
        "pixels_never_observed_clean": int((~summary["visibility"].any(axis=0)).sum()),
        "marking_fragment_proposals": len(lines),
        "confirmed_parking_spaces": None,
        "evaluation_against_human_labels": {"floor_accuracy": None, "marking_precision_recall": None,
                                            "slot_false_positives_and_misses": None, "world_reprojection_error": None}
    }
    write_json(target / "metrics.json", metrics)
    return metrics


def process_phase(root, output, phase):
    started = perf_counter()
    metadata = json.loads((root / phase / "collection.json").read_text(encoding="utf-8"))
    result = {"collection": metadata, "views": {tile: {} for tile in VIEWS}}
    windows = WINDOWS[phase]
    for i, (window, _, _) in enumerate(windows):
        for j, tile in enumerate(VIEWS):
            stamp = perf_counter()
            result["views"][tile][window] = process_views(root / phase / window / tile,
                                                        output / phase / window / tile)
            done = i * len(VIEWS) + j + 1
            total = len(windows) * len(VIEWS)
            progress(f"{phase} geometry | {window} | {tile} | {done}/{total}", started, stamp,
                     (perf_counter() - started) / done * (total - done))
    result["analysis_seconds"] = perf_counter() - started
    write_json(output / f"{phase}-metrics.json", result)
    return result


def compare_two(out, tile, phase, windows, left, right):
    with np.load(out / phase / windows[0] / tile / "reconstruction.npz") as a, \
         np.load(out / phase / windows[1] / tile / "reconstruction.npz") as b:
        common = a["visible"] & b["visible"]
        comparisons = {"common_clean_visibility_fraction": float(common.mean()),
                       "C_floor_iou": jaccard(a["semantic_floor"] & common, b["semantic_floor"] & common),
                       "D_floor_iou": jaccard(a["fused_floor"] & common, b["fused_floor"] & common),
                       "D_floor_iou_full_frame": jaccard(a["fused_floor"], b["fused_floor"]),
                       "V2_temporal_rank": rank_agreement(a["depth_v2"], b["depth_v2"],
                                                        common & np.isfinite(a["depth_v2"]) & np.isfinite(b["depth_v2"])),
                       "DA3_temporal_rank": rank_agreement(a["inverse_da3"], b["inverse_da3"],
                                                         common & np.isfinite(a["inverse_da3"]) & np.isfinite(b["inverse_da3"]))}
    for mode in ("A", "D"):
        for model in ("V2", "DA3"):
            m, n = [item[mode][model] for item in (left, right)]
            comparisons[f"{mode}_{model}_gradient_change_deg"] = angle(
                np.array(m["coefficients_xy1"][:2]), np.array(n["coefficients_xy1"][:2])) if m and n else None
    horizons = [item["B"].get("horizon_xy1") for item in (left, right)]
    both_horizons = all(item["B"]["status"] == "IMAGE_HORIZON_CANDIDATE" for item in (left, right))
    if both_horizons:
        a, b = np.array(horizons)
        probes = np.array([-.35, 0, .35])
        comparisons["B_horizon_max_delta_px"] = float(np.max(np.abs((a[0] - b[0]) * probes + a[2] - b[2])) * 480)
    else:
        comparisons["B_horizon_max_delta_px"] = None
    return comparisons


def supported(metrics, pair):
    threshold = LIMITS
    grade = (pair["common_clean_visibility_fraction"] >= threshold["min_common_witness_fraction"] and
             (pair["D_floor_iou"] or 0) >= threshold["cross_window_floor_iou"] and
             all(pair[f"D_{model}_gradient_change_deg"] is not None and
                 pair[f"D_{model}_gradient_change_deg"] <= threshold["cross_window_gradient_deg"]
                 for model in ("V2", "DA3")) and
             all(x["D"]["accepted_disparity_candidate"] for x in metrics))
    return {
        "method": "D" if grade else "C",
        "disparity_reproducible": bool(grade),
        "projective_candidate": bool(grade and pair["B_horizon_max_delta_px"] is not None and
                                     pair["B_horizon_max_delta_px"] <= threshold["cross_window_horizon_px"] and
                                     all(x["D"]["affine_topview_candidate"] for x in metrics)),
    }


def source_lock():
    folder = Path(__file__).parent
    return {f.name: sha256(f) for f in (folder / "collect.py", folder / "geometry.py", folder / "analyze.py")}


def score_phase(out, results, phase):
    scored = {}
    for tile, data in results["views"].items():
        windows = [row[0] for row in WINDOWS[phase]]
        metrics = [data[name] for name in windows]
        comparison = compare_two(out, tile, phase, windows, *metrics)
        scored[tile] = {"comparison": comparison, "decision": supported(metrics, comparison)}
    return scored


def make_affine_preview(path):
    with np.load(path / "reconstruction.npz") as archive:
        H, visible = archive["candidate_transform"], archive["candidate_coverage"]
    source = read_image(path / "static-background.png")
    preview = cv.warpPerspective(source, H, (480, 480))
    coverage = cv.warpPerspective(visible.astype(np.uint8), H, (480, 480), flags=cv.INTER_NEAREST) > 0
    preview[~coverage] = (28, 30, 36)
    image_write(path / "top-view.png", preview)
    vertices, cells = [], []
    for y in range(0, 472, 8):
        for x in range(0, 472, 8):
            if not coverage[y:y+9, x:x+9].all():
                continue
            face = [(vx / 480 - .5, 0., vy / 480 - .5) for vx, vy in
                    ((x, y), (x + 8, y), (x + 8, y + 8), (x, y + 8))]
            vertices.extend(face)
            cells.append((x / 480 - .5, y / 480 - .5))
    if not cells:
        return []
    obj = ["# Affine camera-local floor evidence, arbitrary units"]
    obj += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in vertices]
    obj += [f"f {i} {i+1} {i+2} {i+3}" for i in range(1, len(vertices), 4)]
    (path / "floor.obj").write_text("\n".join(obj) + "\n", encoding="utf-8")
    return cells


def run(args):
    out = args.output
    lock_path = out / "selection.json"
    identity = source_lock()
    if args.phase == "dev":
        out.mkdir(parents=True, exist_ok=False)
        dev = process_phase(args.observations, out, "dev")
        lock = {"source": identity, "thresholds": LIMITS, "fixed_windows": WINDOWS,
                "video_sha256": dev["collection"]["video_sha256"],
                "vehicle_weights_sha256": dev["collection"]["vehicle_weights_sha256"],
                "views": score_phase(out, dev, "dev")}
        write_json(lock_path, lock)
        return
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock["source"] != identity or lock["thresholds"] != LIMITS:
        raise ValueError("Protocol code changed after development selection. Re-run development first.")
    validation = json.loads((args.observations / "validation/collection.json").read_text(encoding="utf-8"))
    if any(validation[k] != lock[k] for k in ("video_sha256", "vehicle_weights_sha256")):
        raise ValueError("Validation inputs differ from the development manifest.")
    val = process_phase(args.observations, out, "validation")
    scored = score_phase(out, val, "validation")
    results = {}
    for tile in VIEWS:
        selected = lock["views"][tile]["decision"]
        checked = scored[tile]["decision"]
        verified = selected["projective_candidate"] and checked["projective_candidate"]
        recent = out / "validation" / "val2" / tile
        if verified:
            for phase, windows in WINDOWS.items():
                for window, _, _ in windows:
                    make_affine_preview(out / phase / window / tile)
        ready_obj = verified and (recent / "floor.obj").is_file()
        results[tile] = {"development_selection": selected, "held_out_gate": checked,
                         "held_out_temporal_comparison": scored[tile]["comparison"],
                         "affine_floor_mesh": "ESTIMATED_AFFINE" if ready_obj else "UNKNOWN",
                         "slot_search": "DEFERRED_NO_PHYSICAL_BOUNDARY_EVIDENCE",
                         "projective_or_metric_3d": "UNKNOWN", "parking_slots": None}
        label = ("Affine floor patch available" if ready_obj else "UNKNOWN - no validated ground projection")
        if not ready_obj:
            for phase, windows in WINDOWS.items():
                for window, _, _ in windows:
                    image_write(out / phase / window / tile / "top-view.png", preview_message(label))
    write_json(out / "validation-summary.json", results)
    from viewer import generate
    generate(out, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observations", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--phase", required=True, choices=WINDOWS)
    run(p.parse_args())
