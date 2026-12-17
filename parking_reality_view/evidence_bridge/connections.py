"""Unlabelled evidence joins. Inputs contain no location IDs shared across cameras."""
from collections import defaultdict
from itertools import combinations
import numpy as np

METHODS = ("R", "O", "Y", "N", "B")


def aligned(left, right):
    """One use per image per unordered pair and day. Prefer the smallest gap."""
    proposals = [(abs(a-b), min(a,b), a, b) for a in left for b in right if abs(a-b) <= 5]
    seen_a, seen_b = set(), set()
    for _, _, a, b in sorted(proposals):
        if a in seen_a or b in seen_b:
            continue
        seen_a.add(a)
        seen_b.add(b)
        yield a, b


def temporal_center(x, hours):
    """Remove hour-of-day means, then common fluctuations across positions."""
    z = np.asarray(x, float).copy()
    if z.ndim != 2 or len(z) != len(hours) or not np.isfinite(z).all():
        raise ValueError("Invalid unlabelled stream")
    if not z.size:
        return z
    for h in np.unique(hours):
        rows = hours == h
        z[rows] -= z[rows].mean(axis=0)
    active = np.linalg.norm(z, axis=0) > 1e-10
    z -= z.mean(axis=1, keepdims=True)
    z[:, ~active] = 0.
    norms = np.linalg.norm(z, axis=0)
    return z / np.maximum(norms[None, :], 1e-10)


def unique_peaks(scores):
    if not scores.size:
        return np.zeros_like(scores, bool)
    rows = scores >= scores.max(axis=1, keepdims=True) - 1e-10
    cols = scores >= scores.max(axis=0, keepdims=True) - 1e-10
    return rows & cols & (rows.sum(axis=1, keepdims=True) == 1) & (cols.sum(axis=0, keepdims=True) == 1)


def supported(matrices, full, split):
    return np.logical_and.reduce([unique_peaks(m) & (m >= (split if k else full))
                                  for k, m in enumerate(matrices)])


def nominations(data_a, data_b, days):
    """A: time→(detection indicator, luminance). N shifts only B-view brightness by date."""
    rows = []
    if len(days) != 15 or len(set(days)) != 15:
        raise ValueError("Fifteen distinct development dates required")
    for cut, group in enumerate((days[:7], days[7:])):
        for n, day in enumerate(group):
            a, b = data_a[day], data_b[day]
            other = data_b[group[(n+1) % len(group)]]
            for t, u in aligned(a, b):
                v = min(other, key=lambda q: (abs(u-q), q))
                rows.append((cut, (t + u)//120, *a[t], *b[u], other[v][1]))
    counts = [sum(row[0] == k for row in rows) for k in (0, 1)]
    if min(counts) < 40:
        return {k: set() for k in METHODS[1:]}, counts
    splits = (rows, rows[:counts[0]], rows[counts[0]:])
    scores = []
    for batch in splits:
        _, hours, *raw = [np.asarray(z) for z in zip(*batch)]
        oa, ya, ob, yb, yn = [temporal_center(q, hours) for q in raw]
        scores.append((oa.T @ ob, ya.T @ yb, ya.T @ yn))
    occ, light, neg = zip(*scores)

    def joint(signal):
        strong = supported(signal, .70, .50)
        combined = supported([(o + y) * .5 for o, y in zip(occ, signal)], .45, .25)
        return strong | (combined & (signal[0] >= .30) & (occ[0] >= .15))

    masks = dict(B=joint(light), N=joint(neg), O=supported(occ, .45, .25), Y=supported(light, .70, .50))
    return {k: set(map(tuple, np.argwhere(m).tolist())) for k, m in masks.items()}, counts


def edges(pairs):
    return {tuple(sorted((tuple(i), tuple(j)))) for i, j in pairs}


def components(nodes, links):
    graph = {x: set() for x in nodes}
    for i, j in links:
        if i == j:
            raise ValueError("Self link")
        graph[i].add(j)
        graph[j].add(i)
    left = set(graph)
    while left:
        group, to_visit = set(), [left.pop()]
        while to_visit:
            k = to_visit.pop()
            if k in group:
                continue
            group.add(k)
            to_visit.extend(graph[k] - group)
        left -= group
        yield tuple(sorted(group))


def preserve(original, proposed):
    """Approve isolated pairs or complete triangles. Never break or expand through a chain."""
    union = original | proposed
    nodes = {x for e in union for x in e}
    keep = set(original)
    for members in components(nodes, union):
        if len({x[0] for x in members}) != len(members):
            continue
        complete = set(combinations(members, 2))
        if complete <= union:
            keep.update(complete)
    return keep


def for_triple(cameras, candidates, baseline):
    if len(cameras) != 3 or len(set(cameras)) != 3:
        raise ValueError("Exactly three distinct cameras required")
    selected = {"R": baseline}
    for k in METHODS[1:]:
        links = {((a, i), (b, j)) for a, b in combinations(sorted(cameras), 2)
                 for i, j in candidates[a, b][k]}
        selected[k] = preserve(baseline, links)
    return selected


def snapshot(active, links):
    valid = [(u, v) for u, v in links if u in active and v in active]
    groups = sorted(components(active, valid))
    if any(len(group) != len({x[0] for x in group}) or
           not set(combinations(group, 2)) <= links for group in groups):
        raise ValueError("Non-clique in active graph")
    return groups
