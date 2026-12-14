"""Compare full and mutually visible box support. No hidden layout or object labels."""
from collections import defaultdict
from itertools import combinations

import numpy as np

from registration import PAIRS, anchors, bounds, maps


def area(boxes):
    return np.maximum(0, boxes[..., 2:]-boxes[..., :2]).prod(axis=-1)


def clip(boxes, rect):
    return np.concatenate((np.maximum(boxes[..., :2], rect[..., :2]),
                           np.minimum(boxes[..., 2:], rect[..., 2:])), axis=-1)


def iou(a, b):
    inter = area(clip(a[:, None, :], b[None, :, :]))
    return inter / np.maximum(1e-9, area(a)[:, None]+area(b)[None, :]-inter)


def visible(a, b, rect):
    # The trial is restricted to rectangular crop, scale and photometric variation.
    # Axis-aligned envelopes cannot be assumed to describe unrelated camera poses.
    x, y = clip(a, rect), clip(b, rect)
    keep = ((area(x) >= .25*area(a))[:, None] & (area(y) >= .25*area(b))[None, :])
    return iou(x, y)*keep


def possible(reg, detections, common):
    t = maps(reg)
    sizes = reg['sizes']
    all_edges = set()
    for a, b in PAIRS:
        if (a, b) not in t:
            continue
        x = np.asarray(detections[a], float).reshape(-1, 4)
        y = bounds(t[a, b], detections[b])
        if common:
            rect = clip(np.array([0, 0, *sizes[a]]), bounds(t[a, b], [[0, 0, *sizes[b]]])[0])
            if area(rect) <= 0:
                continue
            score = visible(x, y, rect)
        else:
            score = iou(x, y)
        for i, j in zip(*np.where(score >= .5)):
            all_edges.add(((a, int(i)), (b, int(j))))
    return all_edges


def partition(sizes, edges):
    """Only isolated cliques survive. No transitive-only match or competing identity."""
    keys = {(i, j) for i, n in enumerate(sizes) for j in range(n)}
    graph = defaultdict(set)
    for u, v in edges:
        if u not in keys or v not in keys or u[0] == v[0]:
            raise ValueError('invalid competing observation')
        graph[u].add(v)
        graph[v].add(u)
    components, ambiguous = [], []
    while keys:
        stack = [min(keys)]
        used = set()
        while stack:
            u = stack.pop()
            if u in used:
                continue
            used.add(u)
            stack.extend(graph[u]-used)
        keys -= used
        if (len({c for c, _ in used}) == len(used) and
                all(v in graph[u] for u, v in combinations(used, 2))):
            components.append(sorted(used))
        else:
            ambiguous.extend(sorted(used))
            components.extend([[u] for u in sorted(used)])
    return components, ambiguous


def combine(reg, detections, mode):
    if mode not in ('sum3', 'fullbox', 'common'):
        raise ValueError(mode)
    edges = possible(reg, detections, mode == 'common') if mode != 'sum3' else set()
    groups, ambiguous = partition([len(x) for x in detections], edges)
    transforms = anchors(reg)
    mapped = [None if m is None else bounds(m, x) for m, x in zip(transforms, detections)]
    positions = []
    for group in groups:
        if any(mapped[c] is None for c, _ in group):
            positions.append(None)
        else:
            b = np.array([mapped[c][j] for c, j in group])
            positions.append(np.r_[b[:, :2].min(axis=0), b[:, 2:].max(axis=0)].tolist())
    return dict(groups=groups, positions=positions, ambiguous=ambiguous, edges=len(edges),
                map_complete=all(m is not None for m in transforms))


def triplet(images, detections):
    """Complete array-only API. The same individual detections feed all policies."""
    from registration import register
    reg = register(images)
    policies = {k: combine(reg, detections, k) for k in ('sum3', 'fullbox', 'common')}
    return reg, policies
