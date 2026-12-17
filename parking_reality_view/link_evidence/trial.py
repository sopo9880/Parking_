"""Recover only new, one-sided same-ID opportunities. No labels used by observer.py."""
from collections import Counter
import numpy as np
from records import need
from observer import accept, request, ARMS
from associate import rects, match, overlap, window
from diagnosis import endpoint

TYPES = ('hit', 'bad_anchor', 'changed', 'outside', 'misplaced', 'redundant')
SUBSETS = ('small', 'near', 'reveal', 'old', 'now')
FEATURES = ('pairs', 'skip', 'same', 'existing', 'both_missing', 'gt', 'ask', 'reachable',
            'in_gt', 'out_gt', 'history_pairs', 'history_gt', 'history_ask',
            'history_reachable', 'ambiguous', *SUBSETS)
PER_ARM = ('pred', *TYPES, *SUBSETS, 'in_pred', 'in_hit', 'out_pred', 'out_hit',
           'history_pred', 'history_hit', 'history_stale', 'history_bad', 'history_other')
KEYS = (*FEATURES, *(a+'_'+k for a in ARMS for k in PER_ARM))
REPLAY = ('x', 'extra')


def zero():
    return Counter(dict.fromkeys(KEYS, 0))


def conditions(t, x, y):
    i, j = x['index'][t], y['index'][t]
    return [k for k, v in [('small', x['small'][i] or y['small'][j]),
                           ('near', x['near'][i] or y['near'][j]),
                           ('reveal', x['near'][i] and y['visible'][j]-x['visible'][i] >=
                            max(128., x['visible'][i]*.25))] if v]


def targets(x, y, link):
    """Keys refer to the side that still has an unmatched detection."""
    inverse = {v:k for k, v in link.items()}
    tags = x['index'].keys() & y['index'].keys()
    lost = {}
    existing = absent = ambiguous = 0
    for t in tags:
        left, right = x['anchor'].get(t), y['anchor'].get(t)
        if left is not None and right is not None:
            existing += int(link.get(right) == left)
        elif left is None and right is None:
            absent += 1
        elif left is not None and left not in inverse:
            lost['old', left] = ['old', *conditions(t, x, y)]
        elif right is not None and right not in link:
            lost['now', right] = ['now', *conditions(t, x, y)]
        if x['ambiguous'][x['index'][t]] or y['ambiguous'][y['index'][t]]:
            ambiguous += 1
    return dict(same=len(tags), existing=existing, both_missing=absent,
                gt=len(lost), ambiguous=ambiguous), lost


def outcome(source, target, idx, hypothesis):
    tag = source['reverse'].get(idx)
    if tag is None:
        return 'bad_anchor'
    if tag not in target['ids']:
        return 'changed'
    if tag not in target['index']:
        return 'outside'
    if tag in target['anchor']:
        return 'redundant'
    j = target['index'][tag]
    return 'hit' if overlap(hypothesis[None], target['boxes'][j:j+1])[0, 0] >= .50 else 'misplaced'


def historical(bbox, z, x, y, idx):
    t = z['reverse'].get(idx)
    if t is None:
        return 'history_bad'
    if t not in x['ids'] or t not in y['ids']:
        return 'history_stale'
    for c in (x, y):
        j = c['index'].get(t)
        if j is None or t in c['anchor'] or overlap(bbox[None], c['boxes'][j:j+1])[0, 0] < .50:
            return 'history_other'
    return 'history_hit'


def view(states, refs, decisions):
    # All inference (including candidate filtering) is complete by this point.
    a, b, z = states
    r, s, t = refs
    x, y = endpoint(a, r), endpoint(b, s)
    if not x['valid'] or not y['valid']:
        return None
    expected = request(a, b, z)
    need({k:[v[0] for v in vs] for k, vs in decisions.items()} == expected, 'query set changed')
    link = match(overlap(b, a), .30)
    inv = {v:k for k, v in link.items()}
    row, lost = targets(x, y, link)
    meta = Counter(row)
    meta['pairs'] = 1
    for names in lost.values():
        meta.update(names)
    result = {}
    for name, op, c, d, points, used, target in [
            ('old', 'out', x, y, a, inv, s), ('now', 'in', y, x, b, link, r)]:
        keep = set(c['pred'])
        both = window(points, target['zone'])
        labels = {}
        for i in expected[name]:
            if i in keep and both[i]:
                label = outcome(c, d, i, points[i])
                labels[i] = label
                meta['ask'] += 1
                if label == 'hit':
                    need((name, i) in lost, 'not a new opportunity')
                    meta['reachable'] += 1
        # For events, apply the source-side evaluation region only.
        gt = c['boxes'][[j for j, car in enumerate(c['tags']) if car not in d['ids']]]
        meta[op+'_gt'] = len(gt)
        free = [i for i in c['pred'] if i not in used]
        matrix = overlap(points[free], gt)
        result[name] = (op, labels, free, matrix)
    hist = {}
    if z is not None:
        p = endpoint(z, t)
        if p['valid']:
            meta['history_pairs'] = 1
            meta['history_gt'] = sum(1 for tag in p['anchor'] if tag in x['index'] and tag in y['index']
                                     and tag not in x['anchor'] and tag not in y['anchor'])
            mask = window(z, t['zone']) & window(z, r['zone']) & window(z, s['zone'])
            for i in expected['past']:
                if mask[i]:
                    hist[i] = historical(z[i], p, x, y, i)
            meta['history_ask'] = len(hist)
            meta['history_reachable'] = sum(k == 'history_hit' for k in hist.values())
    return meta, result, hist, lost, decisions


def count(view_data, arm, cut, dev=False):
    _, ends, hist, lost, decisions = view_data
    row = Counter()
    for name, (op, labels, free, matrix) in ends.items():
        accepted = accept(decisions[name], arm, cut)
        for i in labels.keys() & accepted:
            label = labels[i]
            row['pred'] += 1
            row[label] += 1
            if label == 'hit':
                row.update(lost[name, i])
        if not dev:
            remaining = [j for j, i in enumerate(free) if i not in accepted]
            row[op+'_pred'] = len(remaining)
            row[op+'_hit'] = len(match(matrix[remaining], .5))
    if not dev:
        for i in hist.keys() & accept(decisions['past'], arm, cut):
            row['history_pred'] += 1
            row[hist[i]] += 1
    return row


def full(v, cut):
    row = zero()
    if v is None:
        row['skip'] = 1
        return row
    row.update(v[0])
    for arm in ARMS:
        row.update({arm+'_'+k:n for k, n in count(v, arm, cut).items()})
    need(set(row) == set(KEYS), 'unrecognized key')
    return row


def calibrate(views):
    active = [v for v in views if v is not None]
    gt = sum(v[0]['gt'] for v in active)
    need(gt > 0, 'no development opportunity')
    grid, cut = {}, {}
    for arm in ('N', 'S', 'P'):
        scores = []
        for i in range(1, 20):
            threshold = i/20.
            tally = Counter()
            for v in active:
                tally.update(count(v, arm, {arm:threshold}, True))
            f = 5*tally['hit'] / (gt + 4*tally['pred'])
            scores.append(dict(cut=threshold, pred=tally['pred'], hit=tally['hit'], f=f))
        grid[arm] = scores
        cut[arm] = max(scores, key=lambda s:(s['f'], s['cut']))['cut']
    return dict(cut=cut, grid=grid, gt=gt, valid=len(active), skipped=len(views)-len(active))
