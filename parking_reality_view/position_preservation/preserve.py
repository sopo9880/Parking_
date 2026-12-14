"""Keep every original, even in conflicts. All proposals are separate measurements."""
from collections import Counter
from itertools import combinations

import numpy as np

from project import METHODS
from fuse import area, clip, iou


def matrix(raw):
    out = np.asarray(raw, dtype=float).reshape(-1, 6)
    if (not np.isfinite(out).all() or np.any(out[:, :2] >= out[:, 2:4]) or
            (out[:, 4] < 0).any() or (out[:, 4] > 1).any()):
        raise ValueError('Invalid observation')
    return out


def competes(left, right):
    a = left[:, None, :4]
    b = right[None, :, :4]
    covers = area(clip(a, b)) >= .50*np.minimum(area(a), area(b))

    def center_inside(x, y):
        p = (x[..., 2:]+x[..., :2])/2
        return ((p >= y[..., :2]) & (p <= y[..., 2:])).all(-1)
    return covers | center_inside(a, b) | center_inside(b, a)


def group_candidates(candidates, identities):
    """Leave connected chains, mixed identities and partial cliques unresolved."""
    relation = competes(candidates, candidates)
    agreement = iou(candidates[:, :4], candidates[:, :4]) >= .50
    seen = np.zeros(len(candidates), bool)
    agreed, rejected = [], []
    for start in range(len(candidates)):
        if seen[start]:
            continue
        remaining, links = [start], []
        while remaining:
            i = remaining.pop()
            if seen[i]:
                continue
            seen[i] = True
            links.append(i)
            remaining.extend(np.flatnonzero(relation[i] & ~seen).tolist())
        unique = len({identities[i][0] for i in links}) == len(links)
        all_pairs = all(agreement[i, j] for i, j in combinations(links, 2))
        if unique and all_pairs:
            ordered = sorted(links, key=lambda i: (-candidates[i, 4], *candidates[i, :4],
                                                    identities[i][0], identities[i][1]))
            agreed.append(ordered)
        else:
            rejected.extend(links)
    return agreed, rejected


def proposals(size, native, crops, layout):
    """Three digital crops of a single physical camera only. Returns additions, never new IDs."""
    w, h = size
    if len(crops) != 3 or len(layout) != 3 or min(w, h) <= 0:
        raise ValueError('Invalid three-crop source')
    normalized = []
    parts = []
    origin = matrix(native)
    audit = Counter()
    for k, (sub, cap) in enumerate(zip(crops, layout, strict=True)):
        l, r, cw, ch = cap
        p = matrix(sub)
        if (not 0 <= l < r <= w or min(cw, ch) < 1 or
                (p[:, :4] < -.01).any() or (p[:, :4] > np.array([cw, ch]*2)+.01).any()):
            raise ValueError('Crop outside source')
        seam = ((l > 0) & (p[:, 0] <= 1)) | ((r < w) & (p[:, 2] >= cw-1))
        q = p.copy()
        q[:, :4] = q[:, :4] * ([(r-l)/cw, h/ch]*2) + [l, 0, l, 0]
        collide = competes(q, origin).any(1)
        keep = ~(collide | seam)
        audit.update(cropped=len(p), at_cut=int(seam.sum()), overlaps_original=int((collide & ~seam).sum()),
                     eligible=int(keep.sum()))
        normalized.extend(q[keep])
        parts.extend((k, j) for j in np.flatnonzero(keep).tolist())
    boxes = matrix(normalized)
    groups, hold = group_candidates(boxes, parts)
    audit.update(competing_observations=len(hold), candidates=len(groups),
                 repeated=sum(len(g) > 1 for g in groups))
    if audit['at_cut']+audit['overlaps_original']+audit['eligible'] != audit['cropped']:
        raise AssertionError('Missing decision')
    if len(hold)+sum(map(len, groups)) != len(boxes):
        raise AssertionError('Candidate multiplicity')
    records = sorted([dict(box=boxes[g[0]].tolist(), voters=[parts[i] for i in g])
                      for g in groups], key=lambda b: (-b['box'][4], *b['box'][:4]))
    all_ids = list(range(len(records)))
    repeated = [i for i, r in enumerate(records) if len(r['voters']) >= 2]
    policies = dict(A=[], B=all_ids, C=repeated, D=all_ids[:len(repeated)])
    if tuple(policies) != METHODS or len(policies['C']) != len(policies['D']):
        raise ValueError('Unequal proposal budget')
    return dict(audit=dict(audit), additions=records, methods=policies)


def selected(result, mode):
    return matrix([result['additions'][i]['box'] for i in result['methods'][mode]])


def displayed(original, result, mode):
    return np.vstack((matrix(original), selected(result, mode)))
