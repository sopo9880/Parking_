"""Post-seal scoring only. None of these functions run inside image acquisition or fusion."""
from collections import Counter
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment

from fuse import area, iou


def frac(n, d):
    return n/d if d else None


def match(x, y):
    """Maximize matching cardinality, then matched IoU. Do not use invalid edges."""
    x = np.asarray(x, float).reshape(-1, 4)
    y = np.asarray(y, float).reshape(-1, 4)
    values = iou(x, y)
    weights = np.where(values >= .5, values+min(len(x), len(y))+1, 0.)
    rows, cols = linear_sum_assignment(weights, maximize=True)
    return {int(i): int(j) for i, j in zip(rows, cols) if weights[i, j] > 0}


def count_metrics(estimate, target):
    e = np.array(estimate, np.int64)-np.array(target, np.int64)
    return dict(n=len(e), displayed=int(sum(estimate)), reference=int(sum(target)),
                mae=np.abs(e).mean(), rmse=np.mean(e*e)**.5, bias=e.mean(),
                max_abs=int(np.abs(e).max()), signed=int(e.sum()), absolute=int(np.abs(e).sum()),
                exact=int((e == 0).sum()), within_one=int((np.abs(e) <= 1).sum()),
                under=int((e < 0).sum()), over=int((e > 0).sum()))


def location(estimated, gt, size, complete=True):
    """Match every full scene. Unprojectable boxes count against precision and coverage."""
    w, h = size
    estimated = np.array([x if x is not None else [-3., -3., -2., -2.] for x in estimated]).reshape(-1, 4)
    gt = np.asarray(gt).reshape(-1, 4)
    mapping = match(estimated, gt)
    hit = np.zeros(len(gt), dtype=bool)
    hit[list(mapping.values())] = True
    tp = len(mapping)
    edge = (((gt[:, :2]/[w, h]) <= .01).any(1) | ((gt[:, 2:]/[w, h]) >= .99).any(1))
    a = area(gt)*(864/max(w, h))**2
    valid = complete and tp == len(gt) == len(estimated)
    row = Counter(images=1, listed=len(estimated), truth=len(gt), tp=tp, fp=len(estimated)-tp,
                  fn=len(gt)-tp, complete=int(complete), joint=int(valid), exact=int(len(gt) == len(estimated)),
                  count_only=int(not valid and len(gt) == len(estimated)))
    for k, mask in (('small', a < 32**2), ('medium', (a >= 32**2) & (a < 96**2)),
                    ('large', a >= 96**2), ('edge', edge), ('interior', ~edge)):
        row[k+'_n'] = int(mask.sum())
        row[k+'_tp'] = int((mask & hit).sum())
    offsets = []
    for i, j in mapping.items():
        diff = (estimated[i]-gt[j]) / [w, h, w, h]
        offsets.append(float(np.linalg.norm((diff[2:]+diff[:2])/2)))
    return row, set(mapping.values()), offsets


def matched_rates(c, offsets):
    out = dict(c)
    out.update(precision=frac(c['tp'], c['listed']), recall=frac(c['tp'], c['truth']),
               f1=frac(2*c['tp'], c['listed']+c['truth']),
               matched_centre_norm_p50_p95=np.percentile(offsets, [50, 95]) if offsets else None)
    for k in ('small', 'medium', 'large', 'edge', 'interior'):
        out[k+'_recall'] = frac(c[k+'_tp'], c[k+'_n'])
    return out


def identity(groups, associations, truth):
    """Decompose the signed error of a displayed count into four nonnegative terms."""
    present = [set() for _ in groups]
    outcome = Counter(consistent_pairs=0, wrong_pairs=0, untested_pairs=0,
                      mixed_groups=0, contaminated=0, exact_supported=0)
    for i, group in enumerate(groups):
        codes = [associations[cam].get(idx) for cam, idx in group]
        present[i].update(a for a in codes if a is not None)
        for a, b in combinations(codes, 2):
            if a is None or b is None:
                outcome['untested_pairs'] += 1
            elif a != b:
                outcome['wrong_pairs'] += 1
            else:
                outcome['consistent_pairs'] += 1
        if len(present[i]) > 1:
            outcome['mixed_groups'] += 1
        if len(group) > 1 and any(a is None for a in codes):
            outcome['contaminated'] += 1
    counts = Counter(i for members in present for i in members)
    missed = truth-len(counts)
    duplicate = sum(v-1 for v in counts.values())
    unassigned = sum(not s for s in present)
    removed = sum(max(0, len(s)-1) for s in present)
    if len(groups)-truth != -missed+duplicate+unassigned-removed or missed < 0:
        raise ValueError('Count decomposition failed')
    eligible = sum(len(m) for m in associations)-len(counts)
    outcome.update(displayed=len(groups), truth=truth, missed=missed,
                   available=len(counts), original_redundancy=eligible,
                   duplicates_remaining=duplicate, unassigned_groups=unassigned, collapsed=removed,
                   exact_count=int(len(groups) == truth),
                   exact_supported=int(missed == duplicate == unassigned == removed ==
                                       outcome['untested_pairs'] == 0),
                   merged_groups=sum(len(g) > 1 for g in groups),
                   pair_opportunities=sum(n*(n-1)//2 for n in
                                          Counter(k for m in associations for k in m.values()).values()))
    return outcome


def identity_rates(c):
    pairs = c['consistent_pairs']+c['wrong_pairs']+c['untested_pairs']
    return dict(c, merged_pairs=pairs, observable_pairs=pairs-c['untested_pairs'],
                unknown_share=frac(c['untested_pairs'], pairs),
                wrong_among_observable=frac(c['wrong_pairs'], pairs-c['untested_pairs']),
                recovered_pair_share=frac(c['consistent_pairs'], c['pair_opportunities']),
                covered=frac(c['available'], c['truth']))
