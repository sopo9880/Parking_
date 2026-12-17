"""VM01 pixel-level scoring. None of this module is imported by the predictor."""
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from data import ARMS, require, unpack


@dataclass
class Patch:
    x: int
    y: int
    p: np.ndarray

    def __post_init__(self):
        self.h, self.w = self.p.shape
        self.area = int(np.count_nonzero(self.p))
        self.r = self.x + self.w
        self.b = self.y + self.h

    def cut(self, l, t, r, b):
        return self.p[t-self.y:b-self.y, l-self.x:r-self.x]


def blob(item, shape):
    h, w = shape
    x, y, dx, dy, _ = item
    require(0 <= x <= x+dx <= w and 0 <= y <= y+dy <= h, 'bad mask boundary')
    a = Patch(x, y, unpack(item))
    require(a.area > 0 or (dx == dy == 0), 'inconsistent empty prediction')
    return a


def rectangle(box, shape):
    """Use pixel centres inside the half-open rectangle; retain empty detections."""
    h, w = shape
    x, y, r, b = np.ceil(np.clip(box, 0, [w, h, w, h])-.5).astype(int).tolist()
    return Patch(x, y, np.ones((b-y, r-x), np.uint8))


def polygon(poly, shape):
    from pycocotools import mask as coco
    h, w = shape
    require(poly and all(len(p) >= 6 and len(p) % 2 == 0 for p in poly), 'bad polygon')
    rle = coco.merge(coco.frPyObjects(poly, h, w))
    n = int(coco.area(rle))
    x, y, dx, dy = map(int, coco.toBbox(rle))
    m = coco.decode(rle)[y:y+dy, x:x+dx].copy()
    result = Patch(x, y, m)
    require(n == result.area, 'annotation area')
    return result


def boxes_xyxy(entries):
    a = np.array([a['bbox'] for a in entries], dtype=float).reshape(-1, 4)
    a[:, 2:] += a[:, :2]
    return a


def allowed(boxes, zone, full):
    if zone is None:
        return np.ones(len(boxes), dtype=bool)
    x, y, w, h = zone
    tl, br = boxes[:, :2], boxes[:, 2:]
    if not full:
        tl = br = (tl+br)*.5
    return np.all(tl >= [x, y], axis=1) & np.all(br <= [x+w, y+h], axis=1)


def bb(a, b, minimum=False):
    wh = np.maximum(0, np.minimum(a[:, None, 2:], b[None, :, 2:]) -
                    np.maximum(a[:, None, :2], b[None, :, :2]))
    inter = wh.prod(2)
    na = np.prod(a[:, 2:]-a[:, :2], axis=1)[:, None]
    nb = np.prod(b[:, 2:]-b[:, :2], axis=1)[None, :]
    denom = np.minimum(na, nb) if minimum else na+nb-inter
    return np.divide(inter, denom, out=np.zeros_like(inter, dtype=float), where=denom > 0)


def match(scores, threshold):
    # A single extra eligible match outweighs any change to the secondary IoU sum.
    m = min(scores.shape)
    rows, cols = linear_sum_assignment(np.where(scores >= threshold, m + 1.0 + scores, 0), maximize=True)
    return {int(u): int(v) for u, v in zip(rows, cols, strict=True) if scores[u, v] >= threshold}


def intersections(a, b):
    result = np.zeros((len(a), len(b)), dtype=np.int64)
    if min(result.shape) == 0:
        return result
    def limits(items):
        return np.array([[k.x, k.y, k.r, k.b] for k in items])
    l1, l2 = limits(a), limits(b)
    lt = np.maximum(l1[:, None, :2], l2[None, :, :2])
    rb = np.minimum(l1[:, None, 2:], l2[None, :, 2:])
    for i, j in zip(*np.where((lt < rb).all(2)), strict=True):
        x, y = lt[i, j]
        r, q = rb[i, j]
        result[i, j] = np.count_nonzero(a[i].cut(x, y, r, q) & b[j].cut(x, y, r, q))
    return result


def overlaps(a, b):
    inter = intersections(a, b)
    union = np.array([k.area for k in a], int)[:, None] + np.array([k.area for k in b], int)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter, dtype=float), where=union > 0)


def exclusive_leak(p, target, neighbor):
    """Pixels predicted for target but annotated for its neighbor alone."""
    l, t, r, b = max(p.x, neighbor.x), max(p.y, neighbor.y), min(p.r, neighbor.r), min(p.b, neighbor.b)
    if r <= l or b <= t:
        return 0
    hit = p.cut(l, t, r, b) & neighbor.cut(l, t, r, b)
    x, y, u, v = max(l, target.x), max(t, target.y), min(r, target.r), min(b, target.b)
    if x < u and y < v:
        hit[y-t:v-t, x-l:u-l] &= 1-target.cut(x, y, u, v)
    return int(np.count_nonzero(hit))


def summarize(pred, gt, pair, small, fixed_ids, mat):
    half = match(mat, .5)
    high = match(mat, .75)
    found = set(high.values())
    hits = {j: float(mat[i, j]) for i, j in fixed_ids.items()}
    paired = {(i, j) for i, j in pair if i in found and j in found}
    leak = exposed = empty_directed = 0
    idx = {j: i for i, j in fixed_ids.items()}
    for g, h in pair:
        for a, b in [(g, h), (h, g)]:
            if a not in idx:
                continue
            m = pred[idx[a]]
            if not m.area:
                empty_directed += 1
                continue
            exposed += 1
            leak += int(exclusive_leak(m, gt[a], gt[b]) * 20 >= m.area)
    stats = Counter(images=1, gt=len(gt), pred=len(pred), tp50=len(half), tp75=len(high),
                    blank=sum(a.area == 0 for a in pred), small=len(small), small75=len(found & small),
                    pairs=len(pair), pair75=len(paired), anchors=len(hits),
                    fixed75=sum(v >= .75 for v in hits.values()),
                    fixed_iou_1e6=sum(round(v*1e6) for v in hits.values()),
                    directed=exposed, leak5=leak, directed_blank=empty_directed)
    return stats, hits, found, paired


def compare(x, y, subset=None):
    keys = set(x) if subset is None else set(x).intersection(subset)
    require(set(x) == set(y), 'anchor sets must match')
    g = sum(x[j] < .75 <= y[j] for j in keys)
    l = sum(y[j] < .75 <= x[j] for j in keys)
    return Counter(n=len(keys), gained=g, lost=l,
                   before_1e6=sum(round(x[j]*1e6) for j in keys),
                   after_1e6=sum(round(y[j]*1e6) for j in keys))


def score(out, ref, shape):
    """One read of full masks for both inclusion rules; never clip by the annotation zone."""
    entries, zone = ref['items'], ref['zone']
    truth = [polygon(a['segmentation'], shape) for a in entries]
    gtbox = boxes_xyxy(entries)
    require(all(t.area > 0 for t in truth), 'empty target: audit before inclusion')
    boxes = {k: np.array(v, dtype=float).reshape(-1, 4) for k, v in out['boxes'].items()}
    preds = {k: [blob(a, shape) for a in items] for k, items in out['masks'].items()}
    preds['R'] = [rectangle(box, shape) for box in boxes['Y']]
    ious = {k: overlaps(preds[k], truth) for k in ARMS}
    for full in ([False, True] if zone else [False]):
        gids = np.where(allowed(gtbox, zone, full))[0]
        gt = [truth[i] for i in gids]
        pair = list(zip(*np.where(np.triu(bb(gtbox[gids], gtbox[gids], True) >= .10, 1)), strict=True))
        small = {j for j, g in enumerate(gt) if g.area < 32**2}
        keeps = {k: np.where(allowed(b, zone, full))[0] for k, b in boxes.items()}
        fixed_ids = {k: match(bb(boxes[k][p], gtbox[gids]), .5) for k, p in keeps.items()}
        stats, hits, found, paired = {}, {}, {}, {}
        for k in ARMS:
            key = k if k in boxes else 'Y'
            p = keeps[key]
            stats[k], hits[k], found[k], paired[k] = summarize(
                [preds[k][i] for i in p], gt, pair, small, fixed_ids[key], ious[k][np.ix_(p, gids)])
        if full:
            yield 'full', stats, {}
            continue
        comparisons = {}
        for trig, before, after in [('all', 'Y', 'C'), ('all', 'S', 'F'), ('neg', 'F', 'N'),
                                    ('zoom', 'N', 'C'), ('zoom', 'S', 'Z'), ('zoom', 'Z', 'C'),
                                    ('all', 'Y', 'S'), ('all', 'Y', 'G')]:
            sub = None if trig == 'all' else {
                j for i, j in fixed_ids['Y'].items() if keeps['Y'][i] in out[trig]}
            comparisons[before+after] = compare(hits[before], hits[after], sub)
        comparisons['redistribution'] = Counter(new=len(found['C'] - found['Y']),
                                                lost=len(found['Y'] - found['C']),
                                                pairs_new=len(paired['C'] - paired['Y']),
                                                pairs_lost=len(paired['Y'] - paired['C']))
        yield 'center', stats, comparisons


def field(out, shape):
    """Agreement is not accuracy. Compute only after predictions are sealed."""
    y = [blob(t, shape) for t in out['masks']['Y']]
    c = [blob(t, shape) for t in out['masks']['C']]
    agreement = np.diag(overlaps(y, c))
    tables = Counter(images=1, proposals=len(y), negative=len(out['neg']), zoom=len(out['zoom']),
                     blank=sum(a.area == 0 for a in c), agree75=int((agreement >= .75).sum()),
                     discord50=int((agreement < .5).sum()),
                     agreement_1e6=sum(round(float(v)*1e6) for v in agreement))
    boxes = np.array(out['boxes']['Y'], dtype=float).reshape(-1, 4)
    near = np.triu(bb(boxes, boxes, True) >= .10, 1)
    tables['near'] = int(near.sum())
    for k, masks in [('Y', y), ('C', c)]:
        areas = np.array([a.area for a in masks])
        denominator = np.minimum(areas[:, None], areas[None, :])
        tables['touch10_'+k] = int((near & (denominator > 0) &
                                    (10*intersections(masks, masks) >= denominator)).sum())
    return tables
