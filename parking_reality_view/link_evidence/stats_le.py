"""Recompute quality gates from published counts. NumPy needed for paired resampling only."""
import argparse
import json
from pathlib import Path

REPORT = Path(__file__).resolve().parent.parent / 'reports' / 'link-evidence'
SEED = 173761
BOOT = 20000
METHODS = ('B', 'K', 'N', 'S', 'P')
EVENTS = ('in', 'out')


def div(n, d):
    return n/d if d else None


def values(c, a, event=None):
    p = a + '_'
    if event:
        p += event + '_'
    g = c[(event + '_' if event else '') + 'gt']
    h, n = c[p+'hit'], c[p+'pred']
    return dict(gt=g, hit=h, pred=n, fp=n-h, fn=g-h, f1=div(2*h, n+g),
                precision=div(h, n), recall=div(h, g), fp_per_pair=div(n-h, c['pairs']))


def differences(c, event):
    b, p = (values(c, arm, event) for arm in ('B', 'P'))
    return dict(reduction=div(b['fp']-p['fp'], b['fp']), lost=b['hit']-p['hit'],
                recall_loss=div(b['hit']-p['hit'], b['gt']),
                f1_gain=p['f1']-b['f1'] if b['f1'] is not None and p['f1'] is not None else None)


def measure(c):
    a = {method:{'recovered':values(c, method),
                 'history':values(c, method, 'history'),
                 **{e:values(c, method, e) for e in EVENTS}} for method in METHODS}
    return dict(methods=a, change={e:differences(c, e) for e in EVENTS},
                link_gain=div(c['P_hit'], c['same']),
                projected_ceiling=div(c['reachable'], c['gt']))


def paired(days):
    import numpy as np
    index = np.random.default_rng(SEED).integers(len(days), size=(BOOT, len(days)))

    def resample(key):
        return np.array([v[key] for v in days], np.int64)[index].sum(axis=1)

    def f(arm, event=''):
        pre = arm + '_' + event
        denom = resample(event + 'gt') + resample(pre+'pred')
        return np.divide(2.*resample(pre+'hit'), denom, out=np.full(BOOT, np.nan), where=denom > 0)

    def interval(arr):
        valid = arr[np.isfinite(arr)]
        if len(valid) == 0:
            return dict(low=None, high=None, n=0)
        lo, hi = np.percentile(valid, [2.5, 97.5])
        return dict(n=int(len(valid)), low=float(lo), high=float(hi))

    result = {'P-'+other:interval(f('P')-f(other)) for other in ('N', 'S', 'K')}
    for event in EVENTS:
        result[event] = interval(f('P', event+'_')-f('B', event+'_'))
    return result


def verdict(total, ci):
    x, u = total['X'], total['U']
    p = values(x, 'P')
    a = {'denominator':p['gt'] >= 100, 'precision':(p['precision'] or 0.) >= .70,
         'recall':(p['recall'] or 0.) >= .30}
    for other in ('N', 'S'):
        a['gain_'+other] = p['f1'] - values(x, other)['f1'] >= .02
        lower = ci['P-'+other]['low']
        a['positive_'+other] = lower is not None and lower > 0
    b = {}
    for event in EVENTS:
        dx, du = differences(x, event), differences(u, event)
        b[event+'_fewer'] = (dx['reduction'] or 0.) >= .10
        b[event+'_retained'] = dx['recall_loss'] is not None and dx['recall_loss'] <= .01
        b[event+'_gain'] = (dx['f1_gain'] or 0.) > 0
        b[event+'_U'] = (u[event+'_gt'] >= 20 and du['recall_loss'] is not None
                         and du['recall_loss'] <= .02)
    return dict(A=all(a.values()), B=all(b.values()), detail_A=a, detail_B=b)


def statistics(counts, ci=None):
    total = counts['total']
    if ci is None:
        ci = paired(counts['blocks']['X'])
    x = total['X']
    omitted = {}
    for camera, v in counts['cameras']['X'].items():
        c = {k:x[k]-v[k] for k in x}
        omitted[camera] = dict(delta={k:values(c, 'P')['f1'] - values(c, k)['f1'] for k in ('N', 'S')},
                               precision=values(c, 'P')['precision'],
                               event_delta={k:differences(c, k)['f1_gain'] for k in EVENTS})
    return dict(results={k:measure(v) for k, v in total.items()}, gate=verdict(total, ci),
                ci=ci, seed=SEED, reps=BOOT, leave_one_out=omitted)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--write', action='store_true')
    opt = p.parse_args()
    if opt.write:
        from records import LAB, save
        result = statistics(json.loads((LAB/'counts.json').read_bytes()))
        save('results.json', result)
    else:
        result = statistics(json.loads((REPORT/'counts.json').read_bytes()))
        if result != json.loads((REPORT/'results.json').read_bytes()):
            raise ValueError('inconsistent pooled results')
    print(result['gate'])
    print(result['ci'])
    for cohort, body in result['results'].items():
        print(cohort, 'precision/recall/F1',
              {a: [round((row['recovered'][k] or 0)*100, 2) for k in ('precision', 'recall', 'f1')]
               for a, row in body['methods'].items()})
        print(body['change'])
