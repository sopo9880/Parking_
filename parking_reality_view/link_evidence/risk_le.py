"""Post-hoc reliability checks; only the frozen X block counts are needed."""
import argparse
import json
from pathlib import Path
from stats_le import REPORT, SEED, BOOT, EVENTS, differences, values


def risk(data):
    import numpy as np
    days = data['blocks']['X']
    cams = data['cameras']['X']
    draw = np.random.default_rng(SEED).integers(len(days), size=(BOOT,len(days)))

    def pooled(k):
        return np.asarray([r[k] for r in days], np.int64)[draw].sum(1)

    def band(n, d):
        a = n[d>0] / d[d>0]
        low, high = np.percentile(a, [2.5,97.5])
        return dict(n=len(a), low=float(low), high=float(high))

    intervals = dict(precision=band(pooled('P_hit'),pooled('P_pred')),
                     recall=band(pooled('P_hit'),pooled('gt')))
    for op in EVENTS:
        b = pooled(f'B_{op}_hit')
        p = pooled(f'P_{op}_hit')
        fp = pooled(f'B_{op}_pred') - b
        intervals[op] = dict(loss=band(b-p,pooled(f'{op}_gt')),
                             fewer=band(fp-(pooled(f'P_{op}_pred')-p),fp))

    def review(row):
        out = {}
        for op in EVENTS:
            diff = differences(row,op)
            base, p = [values(row, k, op) for k in ('B','P')]
            out[op] = dict(lost=diff['lost'], n=base['gt'], gain=diff['f1_gain'],
                           fewer=base['fp']-p['fp'],loss=diff['recall_loss'],
                           over_limit=100*diff['lost'] > base['gt'])
        return out

    return dict(kind='descriptive-only', seed=SEED, reps=BOOT, ci=intervals,
                cameras={k:review(v) for k,v in cams.items()},
                blocks=[review(d) for d in days])


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--write', action='store_true')
    out = risk(json.loads((REPORT/'counts.json').read_bytes()))
    path = REPORT/'risk.json'
    if cli.parse_args().write:
        path.write_text(json.dumps(out, sort_keys=True, indent=2, allow_nan=False)+'\n',
                        encoding='utf8',newline='\n')
    if out != json.loads(path.read_bytes()):
        raise ValueError('risk differs')
    print(out['ci'])
    for key, group in [('cameras',out['cameras'].values()),('days',out['blocks'])]:
        print(key, {op:sum(row[op]['over_limit'] for row in group) for op in EVENTS},
              'either',sum(any(row[op]['over_limit'] for op in EVENTS) for row in group))
