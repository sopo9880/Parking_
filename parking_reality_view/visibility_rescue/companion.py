"""Supplemental, post-primary arms. Never alter the main fused set."""
import numpy as np
from fusion import match, boxes, pairs, iou, add

NEST = ("N", "L", "W")


def residual(base, candidates):
    """Do not reuse any one-to-one correspondence."""
    _, assigned = match(base, candidates, .30)
    return candidates[np.setdiff1d(np.arange(len(candidates)), assigned)]


def companion(base, a, i):
    candidates = pairs(a, i)
    left, right = match(base, candidates, .30)
    empty = boxes([])
    if not len(left):
        return empty
    extra = candidates[np.setdiff1d(np.arange(len(candidates)), right)]
    if not len(extra):
        return empty
    sc = iou(extra, base)
    owner = sc.argmax(axis=1)
    parent = base[owner]
    joined = np.maximum(0, np.minimum(extra[:, 2:4], parent[:, 2:4]) -
                        np.maximum(extra[:, :2], parent[:, :2])).prod(axis=1)
    area = lambda x: (x[:, 2:4] - x[:, :2]).prod(axis=1)
    eligible = (np.isin(owner, left) & (area(extra) <= .60 * area(parent)) &
                (joined >= .70 * area(extra)) & (sc.max(axis=1) >= .10) &
                (iou(extra, candidates[right]).max(axis=1) < .50))
    return add(empty, extra[eligible])


def arms(base, old_a, old_i, low_s, low_a, low_i):
    high = companion(base, old_a, old_i)
    low = companion(base, low_a, low_i)
    accepted, _ = match(low, residual(base, low_s))
    return {k: np.vstack((base, candidate)) for k, candidate in
            zip(NEST, [high, low, low[accepted]], strict=True)}


def cover(active, extras, links):
    """Unlabelled graph only. Suppress newly nominated nodes already seen elsewhere."""
    linked = {x for pair in links for x in pair}
    seen = set(active)
    for a, b in links:
        if a in active or b in active:
            seen.update([a, b])
    return set(active) | ((set(extras) & linked) - seen)
