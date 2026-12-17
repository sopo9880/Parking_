"""Seal one answer per patch before reading development or test rectangles."""
import argparse
from collections import Counter, defaultdict
from time import perf_counter

from records import (pairlist, labels, boxes, code, need, LAB, PRIOR, fixed, read, save,
                     sha, sig, dump, SEED)
from common import image, environment
from observer import init, compare, rects, LEARNED
from learner import load, RECIPE
from trial import view, calibrate, full, zero, REPLAY
import numpy as np
import torch

LOCK = (*RECIPE, 'trial.py', 'run_le.py')


def trials(stage):
    observations = boxes(stage)
    previous = None
    for (x, y), (a, b) in zip(pairlist(stage), observations, strict=True):
        z = earlier = None
        if previous and x['pixel'] == previous[1]['pixel']:
            z, _, earlier = previous
        yield (x, y, z), (rects(a), rects(b), earlier)
        previous = x, y, rects(a)


def config(stage):
    out = dict(stage=stage, code=code(*LOCK), seed=SEED, split=sha(LAB / 'sources.json'),
               models={k:sha(LAB / ('fit-' + k + '.json')) for k in LEARNED},
               detector=sha((LAB / 'base-extra.json') if stage == 'extra'
                            else PRIOR / (stage + '-seal.json')))
    if stage != 'dev':
        out['dev'] = sha(LAB / 'calibration.json')
    return out


def frozen(stage):
    proof = read(LAB / (stage + '-seal.json'))
    need(proof['config'] == config(stage), 'prediction recipe changed')
    return read(fixed(LAB / (stage + '-answers-private.json'), proof['answers']))


def predict(stage):
    init()
    lock = config(stage)
    if (LAB / (stage + '-seal.json')).exists():
        print('already sealed', stage, len(frozen(stage)), flush=True)
        return
    models = {k:load(k) for k in LEARNED}
    examples = []
    durations = []
    totals = Counter()
    cache = {}
    seen = set()
    torch.cuda.reset_peak_memory_stats()
    for photos, (a, b, z) in trials(stage):
        keys = [row['pixel'] for row in photos if row]
        seen.update(keys)
        cache = {row['pixel']:cache[row['pixel']] if row['pixel'] in cache else image(row)[1]
                 for row in photos if row}
        past, now = cache[keys[0]], cache[keys[1]]
        early = cache[keys[2]] if z is not None else None
        torch.cuda.synchronize()
        t = perf_counter()
        result = compare(past, now, early, a, b, z, models)
        torch.cuda.synchronize()
        durations.append((perf_counter()-t)*1000.)
        totals.update({k:len(v) for k, v in result.items()})
        examples.append(dict(key=keys, result=result))
        if len(examples) % 500 == 0:
            print('predicted', stage, len(examples), flush=True)
    need(config(stage) == lock, 'changed configuration')
    out = dict(config=lock, env=environment(), frames=len(seen), pairs=len(examples), counts=totals,
               answers=save(stage + '-answers-private.json', examples, False))
    save(stage + '-seal.json', out)
    elapsed = np.array(durations)
    save(stage + '-cost.json', dict(pairs=len(examples), first_ms=durations[0],
         percentiles_ms=np.percentile(elapsed, [50, 95, 99, 100]).tolist(),
         peak_mib=torch.cuda.max_memory_allocated()/1048576., calls=len(elapsed),
         seal=sha(LAB / (stage + '-seal.json'))))
    print('sealed', stage, out['pairs'], totals, out['answers'], flush=True)


def read_views(stage):
    predictions = frozen(stage)
    reference = labels(stage)
    for ((x, y, z), state), item in zip(trials(stage), predictions, strict=True):
        need(item['key'] == [k['pixel'] for k in (x, y, z) if k], 'prediction order changed')
        truth = [reference[str(r['uid'])] if r else None for r in (x, y, z)]
        yield y, view(state, truth, item['result'])


def develop():
    predict('dev')
    data = [v for _, v in read_views('dev')]
    out = calibrate(data)
    summary = zero()
    for v in data:
        summary.update(full(v, out['cut']))
    out.update(total=summary, seal=sha(LAB / 'dev-seal.json'),
               reference=sha(LAB / 'dev-reference-private.json'))
    save('calibration.json', out)
    print('development', out['cut'], 'opportunities', out['gt'], flush=True)
    for k in ('K', 'N', 'S', 'P'):
        print(k, summary[k+'_hit'], '/', summary[k+'_pred'], flush=True)


def aggregate():
    for stage in REPLAY:
        frozen(stage)
    dev = read(LAB / 'calibration.json')
    cut = dev['cut']
    total = defaultdict(zero)
    by_camera = defaultdict(lambda:defaultdict(zero))
    by_date = defaultdict(lambda:defaultdict(zero))
    private = {}
    for stage in REPLAY:
        details = []
        for row, v in read_views(stage):
            g = 'X' if stage == 'x' else 'U' if row['cam'] == 'ufpr05' else 'C1'
            c = full(v, cut)
            total[g].update(c)
            by_camera[g][row['cam']].update(c)
            by_date[g][row['day']].update(c)
            details.append(c)
        private[stage] = dict(reference=sha(LAB / (stage + '-reference-private.json')),
                              pred=sha(LAB / (stage + '-seal.json')),
                              rows=save(stage + '-trials-private.json', details, False))
    out = dict(total=total, cameras=by_camera, cut=cut, private=private, code=code(*LOCK),
               blocks={k:[v[d] for d in sorted(v)] for k, v in by_date.items()})
    save('counts.json', out)
    for k, v in total.items():
        print(k, 'opportunities', v['gt'], 'ask', v['ask'], 'reachable', v['reachable'], 'history',
              v['history_gt'], 'existing', v['existing'], '/', v['same'], flush=True)
        for arm in ('B', 'K', 'N', 'S', 'P'):
            print(arm, {n:v[arm+'_'+n] for n in ['pred','hit','in_pred','in_hit',
                  'out_pred','out_hit','history_pred','history_hit']}, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('action', choices=['dev', 'predict', 'score'])
    action = cli.parse_args().action
    if action == 'dev':
        develop()
    elif action == 'predict':
        for phase in REPLAY:
            predict(phase)
    else:
        aggregate()
