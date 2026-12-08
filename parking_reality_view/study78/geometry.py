"""Image-only evidence and uncalibrated floor geometry for one fixed camera."""
from dataclasses import dataclass
from itertools import combinations
import warnings

import cv2 as cv
import numpy as np
from scipy.stats import spearmanr

from collect import LABELS
from reconstruct import line_segments


@dataclass
class FloorFit:
    parameters: np.ndarray
    inliers: np.ndarray
    report: dict


def jaccard(a, b):
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else None


def angle(a, b):
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(a @ b / norm, -1, 1)))) if norm > 1e-9 else None


def rank_agreement(a, b, mask):
    x, y = a[mask][::4], b[mask][::4]
    if len(x) < 32 or min(np.ptp(x), np.ptp(y)) <= 1e-8:
        return None
    return float(spearmanr(x, y).statistic)


def masked_median(items, eligible):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        return np.nanmedian(np.where(eligible, items, np.nan), axis=0)


def summarize(observations):
    images = observations["rgb"]
    semantic = observations["semantic"]
    p_floor = observations["floor_prob"].astype(np.float32)
    motion = observations["vehicle_motion"]
    color = np.stack([cv.cvtColor(frame, cv.COLOR_BGR2HSV) for frame in images])
    gray = np.stack([cv.cvtColor(frame, cv.COLOR_BGR2GRAY) for frame in images])
    low, high = np.quantile(gray, [.1, .9], axis=0)
    foreground = (motion > 0) | (semantic == LABELS.index("person"))
    # Approximate glare evidence is separately labelled. It can also flag pale paint.
    glare = ((gray > 225) & (color[:, :, :, 1] < 48) & (p_floor > .32) &
             (((high - low) > 26) | (gray >= 248)))
    saturated = gray >= 248
    dark = gray < 38
    # Exclude thin masks' boundary pixels and monitor seam margins.
    foreground = np.stack([cv.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) != 0
                           for mask in foreground])
    clean = ~(foreground | glare | dark | saturated)
    clean[:, :5] = clean[:, -5:] = False
    clean[:, :, :5] = clean[:, :, -5:] = False
    witnessed = clean.sum(axis=0) >= 2
    floor_hits = (p_floor >= .48) & (semantic == 1) & clean
    support = witnessed & (floor_hits.sum(axis=0) >= 2)
    support &= floor_hits.sum(axis=0) >= .60 * clean.sum(axis=0)

    # Select an actually visible sample at each pixel nearest the clean temporal median.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        center = np.nanmedian(np.where(clean[..., None], images, np.nan), axis=0)
    distance = np.abs(images.astype(np.float32) - np.nan_to_num(center)).sum(axis=-1)
    distance[~clean] = np.inf
    sample_indices = distance.argmin(axis=0)
    y, x = np.indices(witnessed.shape)
    static = images[sample_indices, y, x].copy()
    static[~witnessed] = (30, 31, 36)

    structure = np.zeros_like(support, dtype=np.uint8)
    structure[support] = LABELS.index("floor")
    for label in ("wall", "column", "ceiling"):
        index = LABELS.index(label)
        votes = ((semantic == index) & clean).sum(axis=0)
        structure[witnessed & (votes >= 2) & (votes >= .65 * clean.sum(axis=0))] = index
    # A vehicle that never leaves can never enter the structural background through its mask.
    depths = {}
    for key in ("near_v2", "near_da3"):
        raw = observations[key]
        normalized = np.full_like(raw, np.nan)
        for i, band in enumerate(raw):
            visible = clean[i] & np.isfinite(band)
            if visible.sum() > 100:
                q5, q95 = np.quantile(band[visible], [.05, .95])
                if q95 - q5 > 1e-8:
                    normalized[i] = (band - q5) / (q95 - q5)
        depths[key] = masked_median(normalized, clean)
        depths[key][~witnessed] = np.nan
    return {"static": static, "witnessed": witnessed, "floor": support, "structure": structure,
            "glare": glare.sum(axis=0) >= 2, "glare_per_sample": glare, "dark": dark,
            "saturated": saturated, "foreground": foreground, "visibility": clean,
            "floor_hits": floor_hits, "background_source_index": np.where(witnessed, sample_indices, -1),
            "depths": depths}


def normalized_pixels(shape):
    height, width = shape
    y, x = np.indices(shape, dtype=np.float64)
    # Common x and y unit preserves image-plane angles.
    return np.stack(((x - width / 2) / width, (y - height / 2) / width, np.ones(shape)), axis=-1)


def fit_depth(depth, eligible, witnessed, tolerance=.065):
    """Fit affine disparity with blocked spatial holdout. No metric pose is inferred."""
    if depth is None:
        return None
    coords = normalized_pixels(depth.shape)
    eligible = eligible & np.isfinite(depth)
    rng = np.random.default_rng(78)
    y, x = np.indices(depth.shape)
    held_out = ((x // 24 + (y // 24) * 3) % 5) == 0
    train_idx = np.flatnonzero(eligible & ~held_out)
    if train_idx.size < 250 or (eligible & held_out).sum() < 100:
        return None
    picks = rng.choice(train_idx, size=min(train_idx.size, 2400), replace=False)
    design = coords.reshape(-1, 3)[picks]
    response = depth.ravel()[picks]
    solutions = []
    for _ in range(128):
        ridx = rng.choice(len(design), size=3, replace=False)
        sub = design[ridx]
        if abs(np.linalg.det(sub)) > .002:
            solutions.append(np.linalg.solve(sub, response[ridx]))
    if not solutions:
        return None
    residual = np.abs(design @ np.stack(solutions).T - response[:, None])
    inliers = residual[:, int(np.argmax((residual <= tolerance).sum(axis=0)))] <= tolerance
    if inliers.sum() < 150:
        return None
    coefficients = np.linalg.lstsq(design[inliers], response[inliers], rcond=None)[0]
    err = np.abs(coords @ coefficients - depth)
    assess = err[eligible & held_out]
    agreement = (err <= tolerance) & witnessed & np.isfinite(depth)
    support = agreement & eligible
    hull_pixels = np.column_stack(np.nonzero(support))[::5, ::-1].astype(np.float32)
    spread = float(cv.contourArea(cv.convexHull(hull_pixels)) / depth.size) if len(hull_pixels) >= 3 else 0.
    report = {"coefficients_xy1": coefficients.tolist(), "fit_type": "normalized_affine_disparity",
              "train_inlier_fraction": float(inliers.mean()), "holdout_samples": len(assess),
              "holdout_inlier_fraction": float((assess <= tolerance).mean()),
              "holdout_p50_error_normalized": float(np.median(assess)),
              "support_hull_fraction": spread}
    return FloorFit(coefficients, agreement, report)


def useful_lines(background, domain):
    lines = line_segments(background)
    keep = []
    h, w = domain.shape
    for line in lines:
        if np.linalg.norm(line[1] - line[0]) < 22:
            continue
        x, y = np.rint(np.linspace(*line, 20)).astype(int).T
        if domain[y.clip(0, h - 1), x.clip(0, w - 1)].mean() >= .85:
            keep.append(line)
    return np.array(keep).reshape(-1, 2, 2)


def line_frame(lines, shape):
    h, w = shape
    return (lines - np.array((w / 2, h / 2))) / w


def incidence(lines, vp):
    direction = lines[:, 1] - lines[:, 0]
    rays = vp[:2] - vp[2] * lines.mean(axis=1)
    magnitude = np.linalg.norm(direction, axis=1) * np.linalg.norm(rays, axis=1)
    cross = np.abs(direction[:, 0] * rays[:, 1] - direction[:, 1] * rays[:, 0])
    return cross / np.maximum(magnitude, 1e-9)


def separated_support(lines):
    midpoint = lines.mean(axis=1)
    return len(lines) >= 4 and np.linalg.norm(np.ptp(midpoint, axis=0)) >= .13


def find_vanishing(lines):
    if len(lines) < 4:
        return None
    length = np.linalg.norm(lines[:, 0] - lines[:, 1], axis=1)
    order = np.argsort(length)[-45:]
    points = np.concatenate([lines, np.ones((*lines.shape[:2], 1))], axis=2)
    equations = np.cross(points[:, 0], points[:, 1])
    equations /= np.linalg.norm(equations[:, :2], axis=1)[:, None]
    best, best_score = None, 0.
    for a, b in combinations(order, 2):
        vp = np.cross(equations[a], equations[b])
        norm = np.linalg.norm(vp)
        if norm < 1e-7:
            continue
        vp /= norm
        matches = incidence(lines, vp) < np.sin(np.deg2rad(3))
        # Suppress repeated LSD fragments from the same physical image line.
        distinct = []
        for i in np.argsort(length)[::-1]:
            if matches[i] and not any(
                    min(np.linalg.norm(equations[i] - equations[j]), np.linalg.norm(equations[i] + equations[j])) < .025
                    for j in distinct):
                distinct.append(i)
        if not separated_support(lines[distinct]):
            continue
        score = length[distinct].sum()
        if score > best_score:
            best_score = score
            best = (vp, matches, distinct)
    return best


def geometry(background_a, background_b, domain_a, domain_b):
    shape = domain_a.shape
    a = useful_lines(background_a, domain_a)
    b = useful_lines(background_b, domain_b)
    report = {"fit_segments": len(a), "heldout_segments": len(b), "status": "UNKNOWN"}
    la = line_frame(a, shape)
    lb = line_frame(b, shape)
    families = []
    remaining = la
    for _ in range(2):
        fit = find_vanishing(remaining)
        if fit is None:
            report["reason"] = "two_distinct_vanishing_families_not_supported"
            return report, None
        vp, matched, distinct = fit
        families.append((vp, len(distinct), remaining[distinct]))
        remaining = remaining[~matched]
    p, q = [row[0] for row in families]
    directions = [v[:2] - np.array([0., .14]) * v[2] for v in (p, q)]
    separation = angle(*directions)
    report["fit_family_counts"] = [row[1] for row in families]
    if separation is None or min(separation, 180 - separation) < 25:
        report["reason"] = "vanishing_families_not_directionally_distinct"
        return report, None
    horizon = np.cross(p, q)
    if abs(horizon[1]) < .14 * np.linalg.norm(horizon):
        report["reason"] = "unstable_horizon"
        return report, None
    horizon /= horizon[1]
    residuals = np.column_stack([incidence(lb, v) for v in (p, q)])
    nearest = residuals.argmin(axis=1)
    checks = [lb[(nearest == i) & (residuals[:, i] <= np.sin(np.deg2rad(4)))] for i in range(2)]
    report["heldout_family_counts"] = [len(lines) for lines in checks]
    report["horizon_xy1"] = horizon.tolist()
    report["family_separation_deg"] = min(separation, 180 - separation)
    errors = residuals.min(axis=1)
    if len(errors):
        report["heldout_median_line_residual_deg"] = float(np.degrees(np.arcsin(np.clip(np.median(errors), 0, 1))))
    if any(not separated_support(lines) for lines in checks):
        report["reason"] = "insufficient_heldout_support_for_both_families"
        return report, None
    report["status"] = "IMAGE_HORIZON_CANDIDATE"
    return report, horizon


def top_view_transform(horizon, domain):
    """Affine plane rectification. Without calibration, angle and scale remain unknown."""
    coords = normalized_pixels(domain.shape)
    if domain.sum() < 200:
        return None
    xy = coords[domain]
    denominator = xy @ horizon
    if (denominator <= .045).mean() > .02:
        return None
    # Pixel points become normalized UV, then homography denominator becomes the horizon.
    h, w = domain.shape
    pixel_to_uv = np.array([[1 / w, 0, -.5], [0, 1 / w, -h / (2 * w)], [0, 0, 1]])
    H = np.vstack([np.eye(3)[:2], horizon]) @ pixel_to_uv
    visible = domain & ((coords @ horizon) > .045)
    py, px = np.nonzero(visible)
    points = np.column_stack((px, py)).astype(np.float32)[None]
    flat = cv.perspectiveTransform(points, H)[0]
    lo, hi = flat.min(axis=0), flat.max(axis=0)
    if np.min(hi - lo) <= 1e-6:
        return None
    scale = 460 / max(hi - lo)
    shift = np.array([240., 240.]) - (hi + lo) * scale / 2
    matrix = np.array([[scale, 0, shift[0]], [0, scale, shift[1]], [0, 0, 1.]]) @ H
    return matrix, visible
