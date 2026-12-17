"""LE01-H: use a second detector as an anchor witness, not as an identity label."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
from time import perf_counter
from records import (LAB, HOME, PRIOR, read, sig, sha, chain, need, fixed, save, code,
                     original, SOURCE)
from common import H_SHA, image
from associate import overlap, match, rects, window, truth
from observer import accept
from run_le import trials, frozen, view
from trial import TYPES, count, REPLAY
from stats_le import values

METHODS = ('P', 'A', 'D', 'J', 'H')
VM = Path(os.getenv('VM01_STORE', HOME / 'ParkingVehicleMasks20261217'))
MANIFEST = PRIOR.parent / 'vehicle-masks/lock.json'
FILES = ('witness.py', 'WITNESS_ko.md')


def cached():
    # Read only the previously sealed public detector packets, never the site records.
    check = read(MANIFEST)['public']
    data, digest = {}, []
    for i in range(check['n']):
        packet = (VM/'public'/f'{i:04d}-0.json').read_bytes()
        digest.append(sig(packet))
        row = json.loads(packet)
        need(row['index'] == i and row['part'] == 0 and row['pixel'] not in data, 'VM keys')
        data[row['pixel']] = row['out']['boxes']['H']
    need(chain(digest) == check['rows'], 'VM01 ledger')
    return data


def collect():
    from network import initialize, High
    import numpy as np
    initialize()
    cache, all_h = cached(), {}
    fixed(SOURCE/'network.py', read(PRIOR/'test-config.json')['code']['network.py'])
    detector = High()
    st = perf_counter()
    detector(np.zeros((720, 1280, 3), np.uint8))
    usage = Counter()
    for stage in REPLAY:
        frozen(stage)
        for r in original(stage)['frames'].values():
            key = r['pixel']
            need(key not in all_h, 'duplicate H key')
            if key in cache:
                all_h[key] = cache[key]
                usage['reused'] += 1
            else:
                all_h[key] = detector(image(r)[1]).tolist()
                usage['computed'] += 1
    seal = save('H-private.json', all_h, False)
    proof = dict(weights=H_SHA, vm=read(MANIFEST)['public'], images=len(all_h), usage=usage,
                 source=sha(SOURCE/'network.py'), code=code(*FILES), private=seal)
    save('H-seal.json', proof)
    print('H total', len(all_h), usage, 'seconds including warmup', round(perf_counter()-st, 2))


def side(anchors, support):
    paired = match(overlap(anchors, support), .5)
    used = set(paired.values())
    left = support[[i for i in range(len(support)) if i not in used]]
    return set(paired), left


def signals(a, b, ha, hb, decisions, cut):
    a_ok, a_rest = side(a, ha)
    b_ok, b_rest = side(b, hb)
    out = {m:{'past':[]} for m in METHODS}
    for direction, anchors, source, available in [('old', a, a_ok, b_rest), ('now', b, b_ok, a_rest)]:
        candidates = decisions[direction]
        indices = [v[0] for v in candidates]
        other = {indices[i] for i in match(overlap(anchors[indices], available), .5)}
        p = accept(candidates, 'P', cut)
        for m, subset in [('P', p), ('A', p & source), ('D', p & other), ('J', p & source & other),
                          ('H', other)]:
            out[m][direction] = [row for row in candidates if row[0] in subset]
    return out


def missing_category(point, ref):
    gt = truth(ref)[0]
    near = overlap(point[None], gt)[0]
    inside = window(gt, ref['zone'])
    best = near[inside].max(initial=0.)
    cat = 'remote' if best < .10 else 'imprecise' if best < .50 else 'conflict'
    return cat, int(near[~inside].max(initial=0.) >= .50)


def score():
    proof = read(LAB/'H-seal.json')
    need(proof['code'] == code(*FILES), 'witness changed')
    bank = read(fixed(LAB/'H-private.json', proof['private']))
    main = read(LAB/'counts.json')
    cut = main['cut']
    rows, cams = defaultdict(Counter), defaultdict(lambda:defaultdict(Counter))
    for stage in REPLAY:
        ref = read(fixed(LAB/(stage + '-reference-private.json'), main['private'][stage]['reference']))
        for (photos, state), ans in zip(trials(stage), frozen(stage), strict=True):
            x, y, z = photos
            cohort = 'X' if stage == 'x' else 'U' if y['cam'] == 'ufpr05' else 'C1'
            a, b, _ = state
            ha, hb = (rects(bank[r['pixel']]) for r in (x, y))
            d = ans['result']
            policies = signals(a, b, ha, hb, d, cut)
            refs = [ref[str(r['uid'])] if r else None for r in photos]
            v = view(state, refs, d)
            if v is None:
                continue
            result = Counter()
            for arm in METHODS:
                subset = policies[arm]
                k = count((*v[:4], subset), 'K', cut)
                for name in ('pred', *TYPES, 'small', 'near', 'in_hit', 'in_pred', 'out_hit', 'out_pred'):
                    result[arm+'_'+name] = k[name]
                for key, points, region in [('old', a, refs[0]), ('now', b, refs[1])]:
                    why = v[1][key][1]
                    for item in subset[key]:
                        idx = item[0]
                        if why.get(idx) == 'bad_anchor':
                            cat, outside = missing_category(points[idx], region)
                            result[arm+'_'+cat] += 1
                            result[arm+'_outside_agrees'] += outside
            rows[cohort].update(result)
            cams[cohort][y['cam']].update(result)
    for key, summary in rows.items():
        total = main['total'][key]
        for method in METHODS:
            for item in ('remote', 'imprecise', 'conflict', 'outside_agrees'):
                summary.setdefault(method+'_'+item, 0)
            need(sum(summary[method+'_'+k] for k in ('remote', 'imprecise', 'conflict'))
                 == summary[method+'_bad_anchor'], 'anchor partition')
        need(all(summary[k] == total[k] for k in summary if k.startswith('P_') and k in total),
             'P changed')
        for k in ('pairs', 'gt', 'in_gt', 'out_gt', 'small', 'near'):
            summary[k] = total[k]
        print(key, 'P unmatched', [summary['P_'+j] for j in
              ('remote', 'imprecise', 'conflict', 'outside_agrees')])
        for arm in METHODS:
            perf = values(summary, arm)
            print(arm, perf['hit'], '/', perf['pred'],
                  [None if perf[j] is None else round(perf[j]*100, 2) for j in ('precision', 'recall', 'f1')])
    save('witness.json', dict(seal=sha(LAB/'H-seal.json'), counts=sha(LAB/'counts.json'),
                             rows=rows, cameras=cams))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('step', choices=['collect', 'score'])
    if cli.parse_args().step == 'collect':
        collect()
    else:
        score()
