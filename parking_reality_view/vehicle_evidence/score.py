"""Release aggregate metrics after verifying the complete unlabelled run."""
from collections import Counter
from time import perf_counter
import hashlib

import numpy as np
import scipy

from geometry_score import quality, receipts, source_boxes, summarize_geometry
from inputs import ROOT, NAMES, SPLITS, digest, photos, write_json
from measure import count_metrics, location, matched_rates, identity, identity_rates
from verify import open_seal


def observation(r, raw, img, truth):
    key = r['key']
    if hashlib.sha256(raw).hexdigest() != r['source']:
        raise ValueError('Image mismatch')
    size = r['references']['native']['size']
    receipt = receipts(r, img)
    checks, errs = quality(r, receipt)
    record = dict(key=key, scope=key.split('/')[0], geometry=checks, errors_px=errs,
                  truth=truth.count, estimates={})
    if truth.has_instances:
        assignments = truth.assignments(r, receipt)
        if len(truth.boxes) != truth.count:
            raise ValueError('Inconsistent official counts')
        record['parts'] = dict(local_labels=assignments,
                               assigned=sum(len(q) for q in assignments),
                               detected=sum(len(s['coords']) for s in r['cameras']))
    hit = {}
    for mode in NAMES:
        coords, complete = source_boxes(r, receipt, mode)
        entry = dict(n=len(coords))
        record['estimates'][mode] = entry
        if mode in NAMES[3:]:
            policy = r['policies'][mode]
            entry['ambiguous'] = len(policy['ambiguous'])
        if not truth.has_instances:
            continue
        stats, hit[mode], offsets = location(coords, truth.boxes, size, complete)
        entry.update(location=stats, offsets=offsets)
        if mode in NAMES[3:]:
            entry['identity'] = identity(policy['groups'], assignments, truth.count)
            entry['identity'].update(ambiguous=len(policy['ambiguous']))
    if truth.has_instances:
        ids = set.union(*(set(x.values()) for x in assignments))
        a = hit['native']
        record['ablation'] = Counter(native_and_crops=len(a & ids), native_only=len(a-ids),
                                     crops_only=len(ids-a), neither=truth.count-len(a | ids),
                                     common_removed_hit=len(a-hit['common']),
                                     common_new_hit=len(hit['common']-a),
                                     fullbox_removed_hit=len(a-hit['fullbox']),
                                     fullbox_new_hit=len(hit['fullbox']-a))
        if len(ids) > truth.count:
            raise ValueError('Invalid vehicle index')
    return record


def merge(items):
    total = Counter()
    for c in items:
        total.update(c)
    return total


def rollup(records):
    refs = [r['truth'] for r in records]
    geom = summarize_geometry(merge(r['geometry'] for r in records),
                              [v for r in records for v in r['errors_px']])
    counts, positions, links, conflicts = {}, {}, {}, {}
    annotated = [r for r in records if 'parts' in r]
    for mode in NAMES:
        outputs = [r['estimates'][mode] for r in records]
        counts[mode] = count_metrics([v['n'] for v in outputs], refs)
        if mode in NAMES[3:]:
            conflicts[mode] = dict(ambiguous=sum(v['ambiguous'] for v in outputs),
                                   affected=sum(v['ambiguous'] > 0 for v in outputs))
        gated = [r['estimates'][mode] for r in annotated]
        if not gated:
            continue
        positions[mode] = matched_rates(merge(v['location'] for v in gated),
                                       [x for v in gated for x in v['offsets']])
        if mode in NAMES[3:]:
            links[mode] = identity_rates(merge(v['identity'] for v in gated))
    diag = merge(r['ablation'] for r in annotated)
    paired = {}
    for mode in NAMES[:-1]:
        a = np.array([abs(r['truth']-r['estimates'][mode]['n']) for r in records])
        c = np.array([abs(r['truth']-r['estimates']['common']['n']) for r in records])
        paired[mode] = dict(common_lower=int(sum(c < a)), common_higher=int(sum(c > a)),
                            equal=int(sum(c == a)), diff_mae=(c-a).mean())
    return dict(n=len(records), labeled=len(annotated), counts=counts, locations=positions,
                identities=links, registration=geom, conflicts=conflicts, comparison=paired,
                distinct_views=dict(diag))


def decision(summaries):
    allrows = summaries['overall']
    policy = allrows['counts']['common']
    positions = allrows['locations']
    ids = allrows['identities']['common']
    rules = dict(mae_lower_than_native=policy['mae'] < allrows['counts']['native']['mae'],
                 mae_lower_than_fullbox=policy['mae'] < allrows['counts']['fullbox']['mae'],
                 correct_locations_and_count_more_than_both=all(positions['common']['joint'] >
                     positions[b]['joint'] for b in ('native', 'fullbox')),
                 no_identified_wrong_pairs=ids['wrong_pairs'] == 0,
                 zero_nonoverlap_links=allrows['registration']['null_accepted'] == 0,
                 no_unverified_link_among_labeled=ids['untested_pairs'] == 0)
    for split in SPLITS[:2]:
        s = summaries[split]['locations']
        rules[split+'_f1_at_least_both'] = all(s['common']['f1'] >= s[b]['f1']
                                                for b in ('native', 'fullbox'))
    return dict(requirements=rules, passes_control=all(rules.values()),
                actual_cross_camera_identity='unverified', physical_field_position='unverified',
                production_change=False)


def main():
    t = perf_counter()
    seal, inventory, rows = open_seal()
    # Import annotations only after the blind predictions have all passed validation.
    from annotations import release
    labels, audit = release(rows)
    out = []
    for r, (key, raw, im) in zip(rows, photos(), strict=True):
        if r['key'] != key:
            raise ValueError('Sorted sequence mismatch')
        out.append(observation(r, raw, im, labels[key]))
    write_json(ROOT/'scored-local.json', out)
    summaries = {name: rollup([r for r in out if r['scope'] == name]) for name in SPLITS}
    summaries['overall'] = rollup(out)
    summaries['annotated'] = rollup([r for r in out if 'parts' in r])
    metrics = dict(protocol='2dbb771', base='006571dea938aca8a85bca7d4d4cc167ddcd8fa5',
                   seal_sha256=digest(ROOT/'seal.json'), scored_sha256=digest(ROOT/'scored-local.json'),
                   sources=seal['config'], annotation_audit=audit, inventory=inventory,
                   resources=seal['resources'], scoring_scipy=scipy.__version__,
                   splits=summaries, decision=decision(summaries))
    write_json(ROOT/'metrics.json', metrics)
    print('Scoring time (s)', round(perf_counter()-t, 2))
    for split, m in summaries.items():
        print(split, {k: round(v['mae'], 3) for k, v in m['counts'].items()})
    print(metrics['decision'])


if __name__ == '__main__':
    main()
