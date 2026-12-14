"""Counterfactual diagnostics. Generation metadata stays outside the blind decision API."""
from collections import Counter, defaultdict
from time import perf_counter

import numpy as np

from fuse import combine
from geometry_score import receipts, transforms
from inputs import ROOT, SPLITS, digest, photos, read_json, write_json
from registration import PAIRS
from score import observation, rollup
from verify import open_seal


def known_registration(receipt, height):
    m = transforms(receipt, height)
    return dict(cycle_ok=True, cycle_max_px=0., sizes=[tuple(p[2:]) for p in receipt],
                pairs=[dict(pair=pair, reason='pass', matrix=np.linalg.inv(m[pair[0]]) @ m[pair[1]])
                       for pair in PAIRS])


def regroup(record, img):
    out = record.copy()
    reg = known_registration(receipts(record, img), img.shape[0])
    out['registration'] = reg
    detections = [v['coords'] for v in record['cameras']]
    out['policies'] = {m: combine(reg, detections, m) for m in record['policies']}
    return out


def byprefix(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['key'].split('/')[-1].split('_')[0]].append(r)
    result = {}
    for k, items in sorted(groups.items()):
        s = rollup(items)
        result[k] = dict(n=s['n'], labeled=s['labeled'],
                         mae={name: v['mae'] for name, v in s['counts'].items()},
                         f1={name: v['f1'] for name, v in s['locations'].items()},
                         wrong_pairs=s['identities']['common']['wrong_pairs'] if s['labeled'] else None)
    return result


def main():
    start = perf_counter()
    _, _, rows = open_seal()
    metrics = read_json(ROOT/'metrics.json')
    if metrics['seal_sha256'] != digest(ROOT/'seal.json') or metrics['scored_sha256'] != digest(ROOT/'scored-local.json'):
        raise ValueError('Primary study first')
    frozen = read_json(ROOT/'scored-local.json')
    from annotations import release
    labels, _ = release(rows)
    alternate, delta = [], {m: Counter() for m in ('fullbox', 'common')}
    for r, prior, (key, raw, im) in zip(rows, frozen, photos(), strict=True):
        if not prior['key'] == r['key'] == key:
            raise ValueError('Incorrect lineup')
        clone = regroup(r, im)
        alt = observation(clone, raw, im, labels[key])
        for mode in delta:
            a = r['policies'][mode]['groups']
            b = clone['policies'][mode]['groups']
            p = prior['estimates'][mode]
            q = alt['estimates'][mode]
            before = abs(p['n']-prior['truth'])
            after = abs(q['n']-prior['truth'])
            if 'identity' in p and p['identity']['available'] != q['identity']['available']:
                raise ValueError('Available detection set should not change')
            normal = lambda z: {tuple(sorted(tuple(k) for k in group)) for group in z}
            delta[mode].update(groups_differ=int(normal(a) != normal(b)), count_diff=int(p['n'] != q['n']),
                               lower_error=int(after < before), higher_error=int(after > before),
                               same_error=int(after == before))
        alternate.append(alt)
    result = dict(label='evaluation_only_known_crop_transforms',
                  original_seal=metrics['seal_sha256'], change=delta, prefixes=byprefix(frozen),
                  exact_registration={k: rollup([r for r in alternate if k == r['scope']])
                                      for k in SPLITS})
    result['exact_registration']['overall'] = rollup(alternate)
    write_json(ROOT/'diagnostic.json', result)
    print('Ablation', delta, 'seconds', round(perf_counter()-start, 1))


if __name__ == '__main__':
    main()
