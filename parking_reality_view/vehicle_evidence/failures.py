"""Post-result diagnosis on sealed boxes and public labels. Does not choose a policy."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import PurePosixPath
import numpy as np

from annotations import release
from fuse import iou
from geometry_score import receipts, source_boxes
from inputs import ROOT, digest, photos, read_json, write_json
from measure import match
from verify import open_seal


def crack(values, membership, actual):
    c = Counter()
    for group in values:
        identifiers = [membership[i].get(str(j)) for i, j in group]
        if None in identifiers:
            c['has_unrated_end'] += 1
        if len(set(identifiers)-{None}) < 2:
            continue
        c['mixed'] += 1
        for a, b in combinations(identifiers, 2):
            if a is None or b is None or a == b:
                continue
            c['wrong_pairs'] += 1
            x = np.array([actual[a]])
            y = np.array([actual[b]])
            c['overlapping_source_boxes'] += int(iou(x, y)[0, 0] > 0)
            c['same_source_iou_half'] += int(iou(x, y)[0, 0] >= .5)
    return c


def view_hits(rows, after, labels):
    detail = defaultdict(Counter)
    losses = Counter()
    disagreement = defaultdict(Counter)
    reverse = defaultdict(Counter)
    c = Counter()
    for r, post, (key, _, img) in zip(rows, after, photos(), strict=True):
        if key != r['key'] or key != post['key']:
            raise ValueError('Unpaired frame')
        qty = labels[key].count
        estim = post['estimates']
        n, b, a = (estim[m]['n'] for m in ('native', 'fullbox', 'common'))
        group = PurePosixPath(key).stem.split('_')[0]
        reverse[group].update(samples=1,
                              absolute_saved=abs(n-qty)-abs(a-qty),
                              fullbox_saved=abs(n-qty)-abs(b-qty))
        if n == qty:
            c['native_exact'] += 1
            c['native_exact_remains'] += int(a == qty)
        elif a == qty:
            c['became_exact'] += 1
        if not labels[key].has_instances:
            continue
        receipt = receipts(r, img)
        truth = labels[key].boxes
        w, h = r['references']['native']['size']
        cuts = set(t for p in receipt for t in p[:2])-{0, w}
        by = post['parts']['local_labels']
        hits = {mode: set(match(source_boxes(r, receipt, mode)[0], truth).values())
                for mode in ('native', 'common')}
        per_view = Counter(v for part in by for v in part.values())
        for i, (x1, y1, x2, y2) in enumerate(truth):
            size = (x2-x1)*(y2-y1)*(864/max(w, h))**2
            at_cut = any(x1 < k < x2 for k in cuts)
            edge = min(x1/w, y1/h, 1-x2/w, 1-y2/h) <= .0100000000001
            tags = ['all', 'cut' if at_cut else 'uncut', 'edge' if edge else 'interior',
                    'small' if size < 32**2 else 'large' if size >= 96**2 else 'medium']
            u, v = i in hits['native'], i in hits['common']
            for tag in tags:
                detail[tag].update(total=1, both=int(u and v), only_native=int(u and not v),
                    only_common=int(v and not u), neither=int(not u and not v),
                    crop_evidence_missing=int(per_view[i] == 0),
                    missed_in_both_inputs=int(not u and not per_view[i]))
        for mode in ('common', 'fullbox'):
            disagreement[mode].update(crack(r['policies'][mode]['groups'], by, truth))
            if estim[mode]['location']['exact'] and not estim[mode]['location']['joint']:
                ident = estim[mode]['identity']
                disagreement[mode].update(equal_but_position_failed=1,
                    has_miss=int(ident['missed'] > 0), has_unassigned=int(ident['unassigned_groups'] > 0),
                    has_remaining_duplicate=int(ident['duplicates_remaining'] > 0),
                    has_mixed=int(ident['mixed_groups'] > 0))
        x = estim['native']['location']
        y = estim['common']['location']
        if x['joint'] and not y['joint']:
            losses.update(became_incomplete=1, lost_matched_vehicle=int(y['fn'] > 0),
                          gained_unmatched_box=int(y['fp'] > 0),
                          fp_only=int(y['fp'] > 0 and not y['fn']),
                          fn_only=int(y['fn'] > 0 and not y['fp']),
                          both=int(y['fp'] > 0 and y['fn'] > 0))
        if not x['joint'] and y['joint']:
            losses['became_complete'] += 1
    return dict(exploratory=True, absolute_by_prefix=reverse, count_change=c, object_outcomes=detail,
                joint_losses=losses, discordant=disagreement)


def main():
    _, _, before = open_seal()
    assessed = read_json(ROOT/'scored-local.json')
    if read_json(ROOT/'metrics.json')['scored_sha256'] != digest(ROOT/'scored-local.json'):
        raise ValueError('Frozen outputs were modified')
    labels, _ = release(before)
    result = view_hits(before, assessed, labels)
    write_json(ROOT/'failures.json', result)


if __name__ == '__main__':
    main()
