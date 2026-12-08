"""Video-only monitor rectification and uncalibrated parking evidence."""
import argparse
from itertools import combinations, product
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

PANEL_SIZE = (480, 270)
TILE_NAMES = ("top_left", "top_right", "bottom_left", "bottom_right")
UNKNOWN = "UNKNOWN"


def sample_video(path, count, start, stop):
    cap = cv.VideoCapture(str(path))
    try:
        fps = cap.get(cv.CAP_PROP_FPS)
        length = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or fps <= 0 or length < 1:
            raise ValueError(f"Cannot read video metadata: {path.name}")
        start_frame = round(start * fps)
        end_frame = length - 1 if stop is None else min(length - 1, round(stop * fps))
        if start_frame >= end_frame:
            raise ValueError("The selected time window is empty.")
        indices = np.unique(np.rint(np.linspace(start_frame, end_frame, count)).astype(int))
        frames, times, missed = [], [], []
        shape = None
        for index in indices:
            cap.set(cv.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if not ok:
                missed.append(float(index / fps))
                continue
            shape = frame.shape[:2]
            width = min(960, shape[1])
            frames.append(cv.resize(frame, (width, round(width * shape[0] / shape[1])),
                                    interpolation=cv.INTER_AREA))
            times.append(float((cap.get(cv.CAP_PROP_POS_FRAMES) - 1) / fps))
        if len(frames) < 6:
            raise ValueError("At least six distinct frames must decode.")
        return frames, {"fps": fps, "frame_count": length, "source_width": shape[1],
                        "source_height": shape[0], "decoded_seconds": times,
                        "failed_seek_seconds": missed, "requested_samples": len(indices)}
    finally:
        cap.release()


def line_segments(image, detector="LSD"):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    if detector == "LSD":
        result = cv.createLineSegmentDetector(cv.LSD_REFINE_STD).detect(gray)[0]
    else:
        edges = cv.Canny(gray, 35, 100)
        result = cv.HoughLinesP(edges, 1, np.pi / 360, 28, minLineLength=22, maxLineGap=5)
    if result is None:
        return np.empty((0, 2, 2), dtype=float)
    return result.reshape(-1, 2, 2).astype(float)


def axis_candidates(segments, shape, axis):
    """Cluster long, near-horizontal or near-vertical screen edges."""
    span = shape[1 - axis]
    extent = shape[axis]
    uv = segments[:, :, [axis, 1 - axis]]
    along = np.abs(uv[:, 1, 0] - uv[:, 0, 0])
    across = np.abs(uv[:, 1, 1] - uv[:, 0, 1])
    keep = (along > span * .025) & (across < along * .24)
    uv, along = uv[keep], along[keep]
    slope = (uv[:, 1, 1] - uv[:, 0, 1]) / (uv[:, 1, 0] - uv[:, 0, 0])
    intercept = uv[:, 0, 1] - slope * uv[:, 0, 0]
    midpoint = intercept + slope * span / 2
    limits = ((.015, .28), (.30, .69), (.71, .995))
    candidates = [[] for _ in limits]
    for index in np.argsort(along)[::-1]:
        for region, (lo, hi) in enumerate(limits):
            if not lo * extent <= midpoint[index] <= hi * extent:
                continue
            peers = ((np.abs(midpoint - midpoint[index]) <= extent * .008) &
                     (np.abs(slope - slope[index]) <= .036))
            center = np.average(midpoint[peers], weights=along[peers])
            angle = np.average(slope[peers], weights=along[peers])
            if any(abs(center - old[0]) < extent * .008 and abs(angle - old[1]) < .025
                   for old in candidates[region]):
                continue
            bins = np.zeros(100, bool)
            for ends in uv[peers, :, 0]:
                lo_bin, hi_bin = np.sort((ends * 100 / span).astype(int)).clip(0, 99)
                bins[lo_bin:hi_bin + 1] = True
            coverage = bins.mean()
            if coverage >= .13:
                candidates[region].append((center, angle, coverage))
    return [sorted(region, key=lambda row: row[2], reverse=True)[:6] for region in candidates]


def grid_axis_candidates(segments, shape, axis):
    span, extent = shape[1 - axis], shape[axis]
    ranked = []
    for group in product(*axis_candidates(segments, shape, axis)):
        center, slope, coverage = np.asarray(group).T
        midpoint_error = abs(center[1] - (center[0] + center[2]) / 2) / extent
        slope_error = abs(slope[1] - (slope[0] + slope[2]) / 2)
        if center[2] - center[0] < .50 * extent or midpoint_error > .095 or slope_error > .08:
            continue
        score = coverage.sum() - 1.5 * midpoint_error - 2 * slope_error
        lines = np.column_stack((-slope, np.ones(3), slope * span / 2 - center))
        if axis == 1:
            lines = lines[:, [1, 0, 2]]
        ranked.append((score, lines, coverage))
    return sorted(ranked, key=lambda row: row[0], reverse=True)[:18]


def detect_grid(frame):
    segments = line_segments(frame)
    horizontal = grid_axis_candidates(segments, frame.shape[:2], 0)
    vertical = grid_axis_candidates(segments, frame.shape[:2], 1)
    height, width = frame.shape[:2]
    best, best_score = None, -np.inf
    target = np.float32([[0, 0], [2, 0], [2, 2], [0, 2]])
    grid_reference = np.float32([[[column, row] for column in range(3)] for row in range(3)])
    for (rs, rows, rc), (cs, columns, cc) in product(horizontal, vertical):
        points = np.cross(rows[:, None], columns[None, :])
        if np.min(np.abs(points[:, :, 2])) < .7:
            continue
        grid = (points[:, :, :2] / points[:, :, 2, None]).astype(np.float32)
        if np.any((grid < -.04 * np.array([width, height])) |
                  (grid > 1.04 * np.array([width, height]))):
            continue
        corners = grid[[0, 0, 2, 2], [0, 2, 2, 0]]
        if not cv.isContourConvex(corners) or cv.contourArea(corners) < .34 * width * height:
            continue
        matrix = cv.getPerspectiveTransform(corners, target)
        rectified = cv.perspectiveTransform(grid, matrix)
        residual = np.linalg.norm(rectified - grid_reference, axis=2)
        if residual.max() > .13:
            continue
        # Interior seam must be consistent with the vanishing geometry of the outer grid.
        score = rs + cs - 9 * residual.max() - 4 * residual.mean()
        if score > best_score:
            best, best_score = (grid, np.concatenate((rc, cc))), score
    return best


def panel_quads(grid):
    return [np.array([grid[r, c], grid[r, c + 1], grid[r + 1, c + 1], grid[r + 1, c]])
            for r, c in product(range(2), repeat=2)]


def warp_tiles(frame, grid):
    w, h = PANEL_SIZE
    # Inner crop limits toolbars and seam spill without using camera annotations.
    dst = np.float32([[-.02 * w, -.05 * h], [1.02 * w, -.05 * h],
                      [1.02 * w, 1.02 * h], [-.02 * w, 1.02 * h]])
    return [cv.warpPerspective(frame, cv.getPerspectiveTransform(q.astype(np.float32), dst), (w, h))
            for q in panel_quads(grid)]


def highpass(gray):
    return gray.astype(np.float32) - cv.GaussianBlur(gray, (0, 0), 2).astype(np.float32)


def texture_score(frame):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    interior = highpass(gray)[15:-15, 15:-15]
    return float(np.quantile(np.abs(interior), .75))


def consensus(frames):
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def spatial_features(image, mask):
    sift = cv.SIFT_create(nfeatures=1400, contrastThreshold=.025)
    keypoints, desc = sift.detectAndCompute(cv.cvtColor(image, cv.COLOR_BGR2GRAY), mask)
    xy = np.asarray([k.pt for k in keypoints], dtype=np.float32).reshape(-1, 2)
    return xy, desc


def alignment(first, second):
    xy_a, desc_a = first
    xy_b, desc_b = second
    report = {"status": UNKNOWN, "mutual_matches": 0}
    if min(len(xy_a), len(xy_b)) < 2:
        return report
    matcher = cv.BFMatcher(cv.NORM_L2)

    def best(a, b):
        return {first.queryIdx: first.trainIdx for first, second in matcher.knnMatch(a, b, k=2)
                if first.distance < .72 * second.distance}

    ab = best(desc_a, desc_b)
    ba = best(desc_b, desc_a)
    pairs = [(i, j) for i, j in ab.items() if ba.get(j) == i]
    report["mutual_matches"] = len(pairs)
    if len(pairs) < 12:
        report["reason"] = "insufficient_mutual_matches"
        return report
    a, b = np.array(pairs).T
    a, b = xy_a[a], xy_b[b]
    train = np.random.default_rng(77).permutation(len(a))[:len(a) * 2 // 3]
    holdout = np.setdiff1d(np.arange(len(a)), train)
    matrix, mask = cv.findHomography(a[train], b[train], cv.RANSAC, 3)
    if matrix is None:
        report["reason"] = "homography_fit_failed"
        return report
    errors = np.linalg.norm(cv.perspectiveTransform(a[holdout, None], matrix)[:, 0] - b[holdout],
                            axis=1)
    keep = mask.ravel().astype(bool)
    spread = [cv.contourArea(cv.convexHull(points[train][keep])) / np.prod(PANEL_SIZE)
              if keep.sum() >= 3 else 0. for points in (a, b)]
    report.update(train_inliers=int(keep.sum()), held_out_matches=len(holdout),
                  held_out_within_3_px=int((errors < 3).sum()),
                  held_out_p50_px=float(np.median(errors)), inlier_area_fraction=spread,
                  reason="homography_is_diagnostic_only_without_shared_surface_verification")
    return report


def persistent_lines(background, split_backgrounds, stable, method):
    lines = line_segments(background, method)
    lengths = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)
    selected = lines[lengths >= 26]
    distances = []
    for split in split_backgrounds:
        gray = cv.cvtColor(split, cv.COLOR_BGR2GRAY)
        edges = cv.Canny(gray, 35, 100)
        distances.append(cv.distanceTransform(255 - edges, cv.DIST_L2, 3))
    support = []
    for line in selected:
        xy = np.rint(np.linspace(*line, num=32)).astype(int)
        x, y = xy.T
        y = y.clip(0, stable.shape[0] - 1)
        x = x.clip(0, stable.shape[1] - 1)
        if np.mean(stable[y, x]) >= .75 and min(np.mean(d[y, x] <= 2) for d in distances) >= .75:
            support.append(line)
    return selected, support


def image_write(path, frame):
    ok, encoded = cv.imencode(path.suffix, frame)
    if not ok:
        raise OSError(f"Could not encode {path.name}")
    path.write_bytes(encoded.tobytes())


def caption(frame, label):
    out = cv.copyMakeBorder(frame, 25, 0, 0, 0, cv.BORDER_CONSTANT, value=(20, 21, 25))
    cv.putText(out, label, (9, 18), cv.FONT_HERSHEY_SIMPLEX, .48, (240, 240, 240), 1, cv.LINE_AA)
    return out


def progress(label, started, stage, estimate=None):
    elapsed = perf_counter() - started
    stage_elapsed = perf_counter() - stage
    remaining = "pending first measurements" if estimate is None else f"~{estimate:.1f}s for current stage"
    print(f"{label} | total {elapsed:.1f}s | stage {stage_elapsed:.1f}s | ETA {remaining}", flush=True)


def run(args):
    started = perf_counter()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    cv.setNumThreads(4)
    cv.setRNGSeed(77)
    progress("Sampling video", started, started)
    frames, source = sample_video(args.video, args.samples, args.start, args.stop)
    stages = {"sample_seconds": perf_counter() - started}
    stage = perf_counter()
    progress("Estimating 2x2 monitor grid", started, stage)
    # Compute seams per frame before combining; temporal blur can favor toolbar lines.
    per_frame = [detect_grid(frame) for frame in frames]
    report = {"study": 77, "source": source, "opencv": cv.__version__,
              "coordinate_system": "rectified_camera_pixels", "global_geometry": UNKNOWN,
              "input_annotations": [], "confirmed_slots": None, "stages": stages,
              "monitor_grid": {"status": UNKNOWN, "individual_fit_count": sum(f is not None for f in per_frame)},
              "tiles": {}, "alignment_pairs": []}
    report_path = output / "metrics.json"
    groups = [[fit for fit in subset if fit is not None]
              for subset in (per_frame, per_frame[::2], per_frame[1::2])]
    if min(len(group) for group in groups[1:]) < 3:
        report["monitor_grid"]["reason"] = "grid_unavailable_in_one_or_more_temporal_groups"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    grid = np.median([fit[0] for fit in groups[0]], axis=0)
    coverage = np.median([fit[1] for fit in groups[0]], axis=0)
    split_grids = [np.median([fit[0] for fit in group], axis=0) for group in groups[1:]]
    disagreement = np.linalg.norm(split_grids[0] - split_grids[1], axis=-1)
    report["monitor_grid"].update(grid_xy=grid.tolist(), axis_coverage=coverage.tolist(),
                                  split_grid_p50_px=float(np.median(disagreement)),
                                  split_grid_max_px=float(disagreement.max()),
                                  processing_width=frames[0].shape[1], processing_height=frames[0].shape[0])
    if disagreement.max() > .025 * frames[0].shape[0]:
        report["monitor_grid"]["reason"] = "inconsistent_grid"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    report["monitor_grid"]["status"] = "RECTIFIED_GRID_CANDIDATE"
    shifts = [float(np.max(np.linalg.norm(f[0] - grid, axis=-1))) if f else None
              for f in per_frame]
    report["monitor_grid"]["individual_max_deviation_px"] = shifts
    eligible = [i for i, shift in enumerate(shifts) if shift is not None and shift <= .025 * frames[0].shape[0]]
    report["monitor_grid"]["used_frame_indices"] = eligible
    overlay = frames[len(frames) // 2].copy()
    for name, quad in zip(TILE_NAMES, panel_quads(grid)):
        cv.polylines(overlay, [quad.astype(np.int32)], True, (50, 215, 230), 2, cv.LINE_AA)
        x, y = np.mean(quad, axis=0).astype(int)
        cv.putText(overlay, name, (x - 45, y), cv.FONT_HERSHEY_SIMPLEX, .55, (50, 215, 230), 2)
    image_write(output / "monitor-grid.png", overlay)
    if len(eligible) < .60 * len(frames) or min(sum(i % 2 == k for i in eligible) for k in (0, 1)) < 3:
        report["monitor_grid"].update(status=UNKNOWN, reason="insufficient_stable_frames")
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    warped = [warp_tiles(frames[i], grid) for i in eligible]
    stages["grid_seconds"] = perf_counter() - stage
    stage = perf_counter()
    progress("Comparing static image cues and camera matches", started, stage)
    features = {}
    for name, time_series in zip(TILE_NAMES, zip(*warped)):
        images = list(time_series)
        background = consensus(images)
        split = [consensus([im for i, im in zip(eligible, images) if i % 2 == parity])
                 for parity in (0, 1)]
        texture = texture_score(background)
        tile = {"status": UNKNOWN, "texture_score": texture, "geometry": UNKNOWN}
        report["tiles"][name] = tile
        target = output / name
        target.mkdir()
        image_write(target / "appearance.png", background)
        if texture < 3.0:
            tile["reason"] = "insufficient_image_texture_for_geometry"
            continue
        # A consistently parked vehicle remains in the temporal composite.
        # Stability measures appearance only, with no floor/background semantics.
        stack = np.stack([cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in images])
        p10, p90 = np.quantile(stack, [.10, .90], axis=0)
        stable = (p90 - p10) <= 24
        cv_mask = stable.astype(np.uint8) * 255
        cv_mask[:10] = cv_mask[-10:] = 0
        cv_mask[:, :10] = cv_mask[:, -10:] = 0
        features[name] = spatial_features(background, cv_mask)
        tile.update(status="ACTIVE_VIEW_CANDIDATE", stable_appearance_fraction=float(stable.mean()),
                    sift_keypoints=len(features[name][0]), line_methods={})
        image_write(target / "temporal-stability.png", cv_mask)
        image_write(target / "subset-a.png", split[0])
        image_write(target / "subset-b.png", split[1])
        panels = [caption(background, name + " | temporal composite")]
        for method in ("LSD", "Hough"):
            all_lines, repeated = persistent_lines(background, split, stable, method)
            tile["line_methods"][method] = {"candidates": len(all_lines), "repeated": len(repeated),
                                            "repeated_segments_xy": np.asarray(repeated).tolist()}
            view = background.copy()
            for line in repeated:
                a, b = np.rint(line).astype(int)
                cv.line(view, a, b, (30, 220, 240), 1, cv.LINE_AA)
            panels.append(caption(view, f"{method} | repeated edges: {len(repeated)}"))
        image_write(target / "line-comparison.png", np.hstack(panels))
    for a, b in combinations(features, 2):
        report["alignment_pairs"].append({"views": [a, b], **alignment(features[a], features[b])})
    stages["evidence_seconds"] = perf_counter() - stage
    report["elapsed_seconds"] = perf_counter() - started
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    progress("Geometry experiment finished", started, stage, 0)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path, help="A new, local-only output folder")
    parser.add_argument("--samples", type=int, default=61)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--stop", type=float)
    options = parser.parse_args()
    if options.samples < 6 or not np.isfinite(options.start) or options.start < 0:
        parser.error("Use at least six samples and a finite, nonnegative start time.")
    if options.stop is not None and (not np.isfinite(options.stop) or options.stop <= options.start):
        parser.error("Stop must be finite and greater than start.")
    result = run(options)
    print(json.dumps({"monitor": result["monitor_grid"]["status"], "tiles":
                      {name: tile["status"] for name, tile in result["tiles"].items()}}))
