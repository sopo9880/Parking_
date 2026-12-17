"""Count-based summaries with resampling by date or source camera code, not by vehicle."""
from collections import Counter, defaultdict
import numpy as np
from data import ARMS, require


def rate(a, b):
    return a/b if b else None


def scores(row):
    return dict(f50=rate(2*row['tp50'], row['pred']+row['gt']),
                f75=rate(2*row['tp75'], row['pred']+row['gt']),
                pair=rate(row['pair75'], row['pairs']),
                small=rate(row['small75'], row['small']),
                fixed=rate(row['fixed_iou_1e6'], row['anchors']*1e6),
                leak=rate(row['leak5'], row['directed']))


def resample(blocks):
    """Paired differences: resample the same block indices for both masks."""
    n = len(blocks)
    require(n >= 2, 'insufficient clusters')
    keys = ('tp75', 'tp50', 'pair75', 'pred', 'gt', 'pairs')
    data = np.array([[[blocks[g][k][field] for field in keys] for k in 'YC']
                     for g in sorted(blocks)], dtype=np.int64)
    rng = np.random.default_rng(33157)
    picks = rng.integers(0, n, size=(20000, n))
    d = data[picks].sum(1)
    result = dict(blocks=n, draws=len(d), seed=33157)
    for i, metric in enumerate(['f75', 'f50', 'pair']):
        denom = d[:, :, 3]+d[:, :, 4] if i != 2 else d[:, :, 5]
        keep = denom.min(1) > 0
        vals = d[keep, :, i]*(1 if i == 2 else 2) / denom[keep]
        delta = vals[:, 1] - vals[:, 0]
        result[metric] = dict(interval=np.percentile(delta, [2.5, 97.5]).tolist(),
                              usable=len(delta), positive=int((delta > 0).sum()))
    return result


def gate(groups, confidence):
    tests = {}
    for ds in ['cnr', 'ndis']:
        y, c = [scores(groups[ds][key]) for key in 'YC']
        delta = {k: c[k]-y[k] for k in ['f75', 'f50', 'pair']}
        tests[ds] = dict(delta=delta, f75=delta['f75'] >= .02, f50=delta['f50'] >= -.01,
                         lower=confidence[ds]['f75']['interval'][0] > 0, pair=delta['pair'] >= .02)
    return dict(tests=tests, contour=all(v[k] for v in tests.values() for k in ('f75', 'f50', 'lower')),
                separation=all(v['pair'] for v in tests.values()))


def table():
    return {m:Counter() for m in ARMS}


def merge(a, b):
    for k, v in b.items():
        a[k].update(v)


def percentile(rows):
    return {k: [float(v) for v in np.percentile([r[k] for r in rows], [50, 95])] for k in rows[0]}


def aggregate(rows):
    groups = defaultdict(table)
    contrast = defaultdict(lambda: defaultdict(Counter))
    blocks = defaultdict(lambda: defaultdict(table))
    site = defaultdict(Counter)
    costs = defaultdict(list)
    flags = defaultdict(Counter)
    for r in rows:
        ds = r['source']
        costs[ds].append(r['ms'])
        if ds == 'site':
            site[r['panel']].update(r['site'])
            site['all'].update(r['site'])
            continue
        flags[ds].update(r['flags'])
        if 'stats' not in r:
            continue
        merge(groups[ds], r['stats'])
        if ds != 'pk_camera':
            merge(groups[ds+'_'+r['condition']], r['stats'])
        if 'full' in r:
            merge(groups[ds+'_full'], r['full'])
        merge(contrast[ds], r['compare'])
        merge(blocks[ds][r['block']], r['stats'])
    confidence = {ds:resample(b) for ds, b in blocks.items()}
    # Anonymous block totals suffice to reconstruct paired resampling.
    compact = {ds:[{m:dict(b[g][m]) for m in 'YC'} for g in sorted(b)] for ds, b in blocks.items()}
    return dict(groups=groups, comparisons=contrast, uncertainty=confidence, blocks=compact, field=site,
                inputs=flags, gate=gate(groups, confidence),
                timing={k:dict(n=len(v), ms_p50_p95=percentile(v)) for k, v in costs.items()})
