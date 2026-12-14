"""Pairwise image-space checks on three anonymous inputs, without a parking map."""
from itertools import combinations

import cv2 as cv
import numpy as np

PAIRS = tuple(combinations(range(3), 2))


def project(matrix, points):
    mat = np.asarray(matrix)
    return np.asarray(points) @ mat[:2, :2].T + mat[:2, 2]


def corners(size):
    w, h = size
    return np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)


def bounds(matrix, boxes):
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    points = boxes[:, [[0, 1], [2, 1], [2, 3], [0, 3]]]
    obs = project(matrix, points)
    return np.c_[obs.min(axis=1), obs.max(axis=1)]


def extract(im):
    kp, desc = cv.SIFT_create(nfeatures=1600).detectAndCompute(cv.cvtColor(im, cv.COLOR_BGR2GRAY), None)
    return np.array([p.pt for p in kp]).reshape(-1, 2), desc


def matches(desc1, desc2):
    if desc1 is None or desc2 is None or min(len(desc1), len(desc2)) < 2:
        return {}
    return {a.queryIdx: a.trainIdx for a, b in cv.BFMatcher().knnMatch(desc1, desc2, k=2)
            if a.distance < .75*b.distance}


def support(points):
    # Reject a cluster confined to one small patch or a single repeated stripe.
    if len(points) < 3:
        return False
    return np.linalg.svd(points-points.mean(0), compute_uv=False)[-1] / len(points)**.5 >= 8


def fit(pair, target, source):
    """Map source image to target. Both directions are checked on isolated cells."""
    row = dict(pair=pair, matches=len(target), fitted=0, withheld=0, verified=0)
    if len(target) < 12:
        return dict(row, reason='few_matches')
    # Several oriented SIFT descriptors can share a pixel. Do not count it twice.
    _, keep = np.unique(np.rint(target).astype(int), axis=0, return_index=True)
    target, source = target[keep], source[keep]
    _, keep = np.unique(np.rint(source).astype(int), axis=0, return_index=True)
    target, source = target[keep], source[keep]
    hold = (np.floor(target/48).sum(axis=1) % 3) == 0
    row.update(distinct=len(target), withheld=int(hold.sum()), fit_pool=int((~hold).sum()))
    if hold.sum() < 4 or (~hold).sum() < 8:
        return dict(row, reason='split_support')
    m, ok = cv.estimateAffinePartial2D(source[~hold], target[~hold], method=cv.RANSAC,
                                        ransacReprojThreshold=3., maxIters=2000, confidence=.995)
    if m is None or not np.isfinite(m).all() or abs(np.linalg.det(m[:, :2])) < 1e-8:
        return dict(row, reason='singular')
    matrix = np.vstack([m, [0., 0., 1.]])
    inv = np.linalg.inv(matrix)
    err = np.maximum(np.linalg.norm(project(matrix, source)-target, axis=1),
                     np.linalg.norm(project(inv, target)-source, axis=1))
    train = ~hold
    train[~hold] = ok.ravel().astype(bool)
    train &= err <= 3.
    valid = hold & (err <= 3.)
    row.update(fitted=int(train.sum()), verified=int(valid.sum()),
               held_median_px=float(np.median(err[hold])), held_p95_px=float(np.quantile(err[hold], .95)))
    if train.sum() < 8 or 2*train.sum() < (~hold).sum():
        return dict(row, reason='fit')
    if valid.sum() < 4 or 2*valid.sum() < hold.sum():
        return dict(row, reason='holdout')
    if not all(support(p[mask]) for p in (target, source) for mask in (train, valid)):
        return dict(row, reason='spread')
    return dict(row, reason='pass', matrix=matrix.tolist())


def estimate(pair, features):
    (a, x), (b, y) = [features[i] for i in pair]
    a_to_b = matches(x, y)
    b_to_a = matches(y, x)
    mutual = [(u, v) for u, v in a_to_b.items() if b_to_a.get(v) == u]
    i, j = np.asarray(mutual, dtype=int).reshape(-1, 2).T
    return fit(pair, a[i], b[j])


def maps(results):
    # T[i,j] maps from j to i. Only direct validated transforms can support an ID edge.
    t = {}
    for row in results['pairs']:
        if row['reason'] == 'pass' and results['cycle_ok']:
            a, b = row['pair']
            t[a, b] = np.array(row['matrix'], float)
            t[b, a] = np.linalg.inv(t[a, b])
    return t


def anchors(results):
    # Indirect coordinates may be used for rendering. They may not cause a merge.
    t = maps(results)
    out = [np.eye(3)]
    for i, j in ((1, 2), (2, 1)):
        if (0, i) in t:
            out.append(t[0, i])
        elif (0, j) in t and (j, i) in t:
            out.append(t[0, j] @ t[j, i])
        else:
            out.append(None)
    return out


def register(views):
    if len(views) != 3:
        raise ValueError('exactly three views required')
    features = [extract(im) for im in views]
    sizes = [(im.shape[1], im.shape[0]) for im in views]
    result = dict(sizes=sizes, pairs=[estimate(pair, features) for pair in PAIRS],
                  cycle_ok=True, cycle_max_px=None)
    t = maps(result)
    if len(t) == 6:
        deviations = []
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            p = corners(sizes[a])
            err = project(t[a, b] @ t[b, c] @ t[c, a], p)-p
            deviations.append(float(np.linalg.norm(err, axis=1).max()))
        result.update(cycle_max_px=max(deviations), cycle_ok=max(deviations) <= .01*max(map(max, sizes)))
    return result
