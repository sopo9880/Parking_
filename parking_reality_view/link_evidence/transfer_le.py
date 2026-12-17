"""Post-hoc transfer: use a different detector on the missing side or verify the source."""
from collections import Counter, defaultdict
import argparse
import json
import numpy as np

from records import (LAB, SR, PRIOR, group, code, need, sig, sha, save, read, fixed, chain, pairlist,
                     original, BOOT, SEED)
from observer import rects
from trial import TYPES, SUBSETS, count
from run_le import frozen, trials, view, predict
from witness import signals
from common import image, H_SHA
from stats_le import values

TRANSFER = ('B', 'P', 'H', 'W', 'L')
SCOPE = ('TRANSFER_ko.md', 'transfer_le.py', 'witness.py', 'stats_le.py')
CORE = ('pred', *TYPES, *SUBSETS, 'in_hit', 'in_pred', 'out_hit', 'out_pred')


def collect():
    from network import initialize, High
    initialize()
    predict('test')
    data = original('test')
    old, digests = {}, []
    for i, (x, y) in enumerate(pairlist('test')):
        packet = (SR/'test'/f'{i:05d}.json').read_bytes()
        digests.append(sig(packet))
        item = json.loads(packet)
        need(item['inputs'] == [x['pixel'], y['pixel']] and item['index'] == i, 'pair mismatch')
        need(y['pixel'] not in old, 'duplicate later image')
        old[y['pixel']] = item['raw']['H']
    need(chain(digests) == read(PRIOR/'test-seal.json')['outputs'], 'SR01 H changed')
    used = len(old)
    print('reuse H', used, flush=True)
    high = High()
    high(np.zeros((720, 1280, 3), np.uint8))
    for r in data['frames'].values():
        k = r['pixel']
        if k not in old:
            old[k] = high(image(r)[1]).tolist()
    need(len(old) == len(data['frames']), 'incomplete H')
    save('transfer-seal.json', dict(reused=used, computed=len(old)-used, weights=H_SHA,
         code=code(*SCOPE), private=save('transfer-H-private.json', old, False),
         predictions=sha(LAB/'test-seal.json'), diagnosis=sha(LAB/'diagnosis.json'),
         discovery=sha(LAB/'witness.json')))
    print('H', len(old), 'sealed', flush=True)


def policies(a, b, ha, hb, d, cut):
    support = signals(a, b, ha, hb, d, cut)
    out = {k:{'past':[]} for k in TRANSFER}
    for direction in ('old', 'now'):
        def selected(m):
            return {v[0] for v in support[m][direction]}
        p, h, constraint = selected('P'), selected('H'), selected('A')
        rules = {'B':set(), 'P':p, 'H':h, 'W':p | h, 'L':h | constraint}
        for name, chosen in rules.items():
            out[name][direction] = [r for r in d[direction] if r[0] in chosen]
    return out


def tally(v, choices):
    if v is None:
        return Counter(skip=1)
    output = Counter(skip=0)
    for k in ('pairs', 'same', 'existing', 'gt', 'reachable', 'ask', 'in_gt', 'out_gt', *SUBSETS):
        output[k] = v[0][k]
    for name, d in choices.items():
        c = count((*v[:4], d), 'K', {})
        for item in CORE:
            output[name+'_'+item] = c[item]
    return output


def intervals(days):
    rng = np.random.default_rng(SEED)
    ids = rng.integers(0, len(days), size=(BOOT, len(days)))
    def pooled(key):
        return np.asarray([row.get(key, 0) for row in days], np.int64)[ids].sum(1)
    def f1(k):
        denom = pooled('gt') + pooled(k+'_pred')
        return np.divide(2.*pooled(k+'_hit'), denom, out=np.full(BOOT, np.nan), where=denom > 0)
    out = {}
    for arm in ('P', 'H', 'W'):
        delta = f1('L') - f1(arm)
        valid = delta[np.isfinite(delta)]
        need(len(valid) > 0, 'no informative date')
        lo, hi = np.percentile(valid, (2.5, 97.5))
        out[arm] = dict(n=len(valid), low=float(lo), high=float(hi))
    return out


def verdict(total, ci):
    conditions = {}
    for g in ('cnr', 'ufpr05'):
        row = total[g]
        l = values(row, 'L')
        checks = {'precision':(l['precision'] or 0.) >= .70}
        for arm in ('P', 'H'):
            checks['gain_'+arm] = l['f1'] - values(row, arm)['f1'] >= .01
            checks['positive_'+arm] = ci[g][arm]['low'] > 0.
        for op in ('in', 'out'):
            loss = (row['B_'+op+'_hit'] - row['L_'+op+'_hit']) / row[op+'_gt']
            checks['retained_'+op] = loss <= .01
        conditions[g] = checks
    return dict(passed=all(all(c.values()) for c in conditions.values()), checks=conditions)


def score():
    proof = read(LAB/'transfer-seal.json')
    need(proof['code'] == code(*SCOPE) and proof['predictions'] == sha(LAB/'test-seal.json'),
         'transfer recipe')
    other = read(fixed(LAB/'transfer-H-private.json', proof['private']))
    ans = frozen('test')
    diag = read(fixed(LAB/'diagnosis.json', proof['diagnosis']))
    labels = read(fixed(LAB/'test-reference-private.json', diag['reference']))
    cut = read(LAB/'calibration.json')['cut']
    total, cameras = defaultdict(Counter), defaultdict(Counter)
    blocks = defaultdict(lambda:defaultdict(Counter))
    details = []
    for (photos, state), item in zip(trials('test'), ans, strict=True):
        x, y, z = photos
        need(item['key'] == [p['pixel'] for p in photos if p], 'wrong pair')
        ha, hb = (rects(other[p['pixel']]) for p in (x, y))
        a, b, _ = state
        v = view(state, [labels[str(r['uid'])] if r else None for r in photos], item['result'])
        choice = policies(a, b, ha, hb, item['result'], cut)
        c = tally(v, choice)
        g = group(y['cam'])
        total[g].update(c)
        cameras[y['cam']].update(c)
        blocks[g][y['day']].update(c)
        details.append(c)
    days = {g:[d[k] for k in sorted(d)] for g, d in blocks.items()}
    ci = {g:intervals(v) for g, v in days.items()}
    gate = verdict(total, ci)
    for g, table in total.items():
        old = diag['groups'][g]
        need(table['gt'] == old['all']['now_free'] + old['all']['old_free'] and
             table['existing'] == old['all']['hit'] and table['same'] == old['all']['same'],
             'original diagnostic opportunity mismatch')
        print(g, table['gt'], 'opportunities', ci[g], flush=True)
        for m in TRANSFER[1:]:
            stats = values(table, m)
            print(m, stats['hit'], stats['pred'],
                  [round((stats[k] or 0)*100, 2) for k in ('precision', 'recall', 'f1')], flush=True)
    save('transfer.json', dict(total=total, cameras=cameras, blocks=days, ci=ci, gate=gate,
         private=save('transfer-trials-private.json', details, False),
         seal=sha(LAB/'transfer-seal.json')))
    print(gate, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('action', choices=['collect', 'score'])
    if cli.parse_args().action == 'collect':
        collect()
    else:
        score()
