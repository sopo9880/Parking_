"""Conservative motion segments, held-out track directions and motion diagnostics."""
from collections import defaultdict
from itertools import combinations

import numpy as np

from track import FPS, PROTOCOL

CONF = PROTOCOL["track"]


def normalized(points, w=480, h=270):
    return (np.asarray(points, dtype=float) - [w/2, h/2]) / w


def report_line(points):
    center = points.mean(axis=0)
    _, _, vh = np.linalg.svd(points - center, full_matrices=False)
    axis = vh[0]
    along = (points - center) @ axis
    side = (points - center) @ np.array([-axis[1], axis[0]])
    return axis, along, side


def is_straight(rows):
    xy = np.asarray([r["contact"] for r in rows])
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    net = np.linalg.norm(xy[-1] - xy[0])
    if net < CONF["straight_min_displacement_px"] or step.max() > 26 or net < .83 * step.sum():
        return False
    sizes = np.asarray([np.sqrt(max(1, (r["box"][2]-r["box"][0])*(r["box"][3]-r["box"][1])))
                        for r in rows])
    if np.max(np.abs(np.diff(np.log(sizes)))) > .45:
        return False
    _, along, side = report_line(xy)
    directions = np.diff(along) * np.sign(along[-1] - along[0])
    return bool(np.quantile(np.abs(side), .9) <= CONF["straight_max_p90_residual_px"] and
                (directions < -1.2).mean() <= CONF["straight_max_reversal_fraction"])


def contiguous(rows):
    group = []
    for row in rows:
        if row["contact"] is None or (group and
                (row["frame"] - group[-1]["frame"])/FPS > CONF["straight_max_gap_s"]):
            if group:
                yield group
            group = []
        if row["contact"] is not None:
            group.append(row)
    if group:
        yield group


def track_segments(tracks):
    segments, turns, transitions = [], [], []
    min_n = CONF["straight_min_positions"]
    for track, rows in sorted(tracks.items()):
        for run in contiguous(rows):
            if len(run) < min_n:
                continue
            xy = np.asarray([r["contact"] for r in run])
            step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
            if np.max(np.ptp(xy, axis=0)) < 9:
                continue
            best = []
            for n in range(0, len(run)-min_n+1, 3):
                slice_ = run[n:n+12]
                for last in (len(slice_), min_n):
                    piece = slice_[:last]
                    if is_straight(piece):
                        if not best or piece[0]["frame"] > best[-1][-1]["frame"]:
                            best.append(piece)
                        elif (piece[-1]["frame"] > best[-1][-1]["frame"] and
                              is_straight(best[-1] + [r for r in piece if r["frame"] > best[-1][-1]["frame"]])):
                            previous = best[-1][-1]["frame"]
                            best[-1] += [r for r in piece if r["frame"] > previous]
                        break
            for piece in best:
                xy2 = np.asarray([r["contact"] for r in piece])
                axis, along, _ = report_line(xy2)
                center = xy2.mean(axis=0)
                start, end = center + along[0]*axis, center + along[-1]*axis
                direction = end - start
                segments.append({"id": track, "start": piece[0]["frame"]/FPS,
                                 "end": piece[-1]["frame"]/FPS, "line": [start.tolist(), end.tolist()],
                                 "motion_angle_deg": float(np.degrees(np.arctan2(direction[1], direction[0]))),
                                 "box_area_ratio": ((piece[-1]["box"][2]-piece[-1]["box"][0]) *
                                                    (piece[-1]["box"][3]-piece[-1]["box"][1])) /
                                                   max(1, (piece[0]["box"][2]-piece[0]["box"][0]) *
                                                          (piece[0]["box"][3]-piece[0]["box"][1]))})
            # Flag total turning over two consecutive 1.5-second chords. Abrupt 180-degree
            # flips are excluded as direction changes, not treated as steering.
            chords = xy[3:] - xy[:-3]
            for i in range(3, len(chords), 6):
                u, v = chords[i-3], chords[i]
                denom = np.linalg.norm(u)*np.linalg.norm(v)
                if denom > 42:
                    cosine = (u @ v)/denom
                    if -.62 <= cosine < .68:
                        turns.append({"id": track, "seconds": run[i]["frame"]/FPS})
            if len(step) >= 10:
                for key, before, after in (("possible_stop_near_parking", step[:5], step[-5:]),
                                           ("possible_departure_from_stop", step[-5:], step[:5])):
                    if np.median(before) >= 3 and max(after) <= 1.8:
                        transitions.append({"id": track, "cue": key, "start": run[0]["frame"]/FPS,
                                            "end": run[-1]["frame"]/FPS})
    return segments, turns, transitions


def incidence(lines, vp):
    delta = lines[:, 1] - lines[:, 0]
    ray = vp[:2] - vp[2] * lines.mean(axis=1)
    det = delta[:, 0] * ray[:, 1] - delta[:, 1] * ray[:, 0]
    return np.degrees(np.arcsin(np.clip(np.abs(det) /
                     np.maximum(np.linalg.norm(delta, axis=1)*np.linalg.norm(ray, axis=1), 1e-9), 0, 1)))


def vanishing_groups(segments):
    # Choose each track's longest fragment to ensure one vote per track;
    # disjoint IDs provide pixel-transfer checks with no repeated track in fitting.
    one = {}
    for s in segments:
        line = normalized(s["line"])
        length = np.linalg.norm(line[1] - line[0])
        if s["id"] not in one or length > one[s["id"]][0]:
            one[s["id"]] = (length, line)
    ids = list(sorted(one))
    test = set(ids[::3])
    train = [i for i in ids if i not in test]
    if len(ids) < CONF["support_min_unique_tracks"] or len(train) < CONF["vp_train_min_unique_tracks"]:
        return {"unique_tracks": len(ids), "families": [], "reason": "INSUFFICIENT_INDEPENDENT_TRACKS"}
    candidates = []
    while len(train) >= CONF["vp_train_min_unique_tracks"]:
        train_lines = np.asarray([one[i][1] for i in train])
        eq = np.cross(np.c_[train_lines[:, 0], np.ones(len(train))],
                      np.c_[train_lines[:, 1], np.ones(len(train))])
        eq /= np.linalg.norm(eq[:, :2], axis=1, keepdims=True)
        best = None
        weights = np.asarray([one[i][0] for i in train])
        for i, j in combinations(np.argsort(weights)[-45:], 2):
            vp = np.cross(eq[i], eq[j])
            norm = np.linalg.norm(vp)
            if norm < 1e-6:
                continue
            vp /= norm
            agree = incidence(train_lines, vp) <= CONF["vp_inlier_deg"]
            key = (int(agree.sum()), float(weights[agree].sum()))
            if best is None or key > best[0]:
                best = (key, agree)
        if not best or best[0][0] < CONF["vp_train_min_unique_tracks"]:
            break
        agree = best[1]
        fit = eq[agree]
        _, _, vh = np.linalg.svd(fit)
        vp = vh[-1]
        vp *= 1 if vp[2] >= 0 else -1
        sample = [t for t in sorted(test)]
        held = np.asarray([one[i][1] for i in sample]).reshape(-1, 2, 2)
        errors = incidence(held, vp)
        hits = errors <= CONF["vp_inlier_deg"]
        # Independent endpoint prediction: ray from a held-out segment's first point
        # to the train-only vanishing point, tested at its second endpoint.
        if len(held):
            p, q = held[:, 0], held[:, 1]
            ray = vp[:2] - p*vp[2]
            d = q-p
            pixel = 480*np.abs(d[:, 0]*ray[:, 1]-d[:, 1]*ray[:, 0])/np.maximum(np.linalg.norm(ray, axis=1), 1e-9)
        else:
            pixel = np.array([])
        supported = bool(hits.sum() >= CONF["vp_holdout_min_unique_tracks"])
        # Greater spread means vanishing direction is less vulnerable to coincident image lines.
        separated = np.linalg.norm(np.ptp(train_lines[agree].mean(axis=1), axis=0)) >= .10
        candidates.append({"vp_normalized": vp.tolist(), "fitted_ids": [i for i, a in zip(train, agree) if a],
                           "tested_ids": sample, "tested_inlier_ids": [i for i, a in zip(sample, hits) if a],
                           "heldout_endpoint_residual_px": pixel.tolist(),
                           "heldout_direction_error_deg": errors.tolist(), "supported": bool(supported and separated)})
        test.difference_update(i for i, h in zip(sample, hits) if h)
        train = [i for i, a in zip(train, agree) if not a]
        if len(candidates) >= 3:
            break
    good = [x for x in candidates if x["supported"]]
    separated_pairs = []
    for a, b in combinations(good, 2):
        u, v = (np.asarray(x["vp_normalized"]) for x in (a,b))
        aim = np.array([0., .15])
        r, s = u[:2]-u[2]*aim, v[:2]-v[2]*aim
        dot = abs((r@s)/max(np.linalg.norm(r)*np.linalg.norm(s),1e-8))
        if np.degrees(np.arccos(np.clip(dot, 0, 1))) >= CONF["vp_min_direction_sep_deg"]:
            separated_pairs.append([good.index(a), good.index(b)])
    return {"unique_tracks": len(ids), "families": candidates, "supported_families": len(good),
            "independent_direction_pairs": separated_pairs}


def read_tracks(path):
    import json
    data = defaultdict(lambda: defaultdict(list))
    with path.open(encoding="utf8") as handle:
        for raw in handle:
            row = json.loads(raw)
            data[row["tile"]][row["id"]].append(row)
    return data
