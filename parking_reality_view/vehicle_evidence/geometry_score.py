"""Use the true image layout for evaluation only, never for the association API."""
from collections import Counter
from itertools import combinations

import numpy as np

from inputs import panels
from registration import anchors, corners, maps, project


def transforms(receipt, height):
    return [np.array([[(right-left)/w, 0, left], [0, height/h, 0], [0, 0, 1.]])
            for left, right, w, h in receipt]


def receipts(row, source):
    """Verify point of origin and recreate the privately held generation record."""
    if row['references']['native']['size'] != [source.shape[1], source.shape[0]]:
        raise ValueError('Source dimension changed')
    _, receipt = panels(source, row['key'])
    if [list(x[2:]) for x in receipt] != row['registration']['sizes']:
        raise ValueError('Acquisition changed')
    return receipt


def quality(row, receipt):
    sizes = row['registration']['sizes']
    w, h = row['references']['native']['size']
    expected = transforms(receipt, h)
    counters = Counter(n=1, attempted=3, accepted=0, null_accepted=0,
                       null_raw_pass=0, wrong=0, covered=0, full=0, rejected_cycle=0)
    errors = []
    t = maps(row['registration'])
    ctrl = row['control']
    counters['null_accepted'] += len(maps(ctrl))//2
    counters['null_raw_pass'] += sum(f['reason'] == 'pass' for f in ctrl['pairs'])
    counters['rejected_cycle'] = int(not row['registration']['cycle_ok'])
    for pair in row['registration']['pairs']:
        counters['pair_'+pair['reason']] += 1
    for a, b in combinations(range(3), 2):
        if (a, b) not in t:
            continue
        both = []
        for i, j in [(a, b), (b, a)]:
            p = corners(sizes[j])
            pred = project(t[i, j], p)
            actual = project(np.linalg.inv(expected[i]) @ expected[j], p)
            both.append(float(np.max(np.linalg.norm(pred-actual, axis=1))))
        err = max(both)
        errors.append(err)
        counters['accepted'] += 1
        counters['wrong'] += int(err > .01 * max(sizes[a]))
    counters['full'] = int(len(t) == 6)
    counters['covered'] = int(all(s is not None for s in anchors(row['registration'])))
    return counters, errors


def source_boxes(row, receipt, mode):
    """Return model boxes in evaluation coordinates only. Includes missing map entries."""
    w, h = row['references']['native']['size']
    if mode in row['references']:
        single = row['references'][mode]
        x, y = single['size']
        return (np.asarray(single['coords']).reshape(-1, 4) * [w/x, h/y, w/x, h/y]).tolist(), True
    combined = row['policies'][mode]
    left, right, cw, ch = receipt[0]
    factors = np.array([(right-left)/cw, h/ch]*2)
    offset = np.array([left, 0, left, 0])
    out = [None if q is None else (np.array(q)*factors+offset).tolist()
           for q in combined['positions']]
    return out, combined['map_complete']


def summarize_geometry(c, errors):
    return dict(c, corner_max_px_p50_p95_max=np.percentile(errors, [50, 95, 100]) if errors else None)
