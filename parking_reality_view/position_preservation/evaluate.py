"""Independent object and occupancy endpoints. Never use either for inference."""
from collections import Counter
from time import perf_counter as timer

import numpy as np

from project import LAB, PUBLIC, METHODS, read_json, write_json, digest, hashes
from decisions import verify, STAMP
from acquire import load, LOCK


def benchmark(records, source):
    out = {}
    for name in PUBLIC:
        relevant = [r for r in records if r['dataset'] == name]
        tally = Counter()
        for r in relevant:
            seen = r['evidence']
            tally.update(seen['audit'])
            assert len(seen['methods']['C']) == len(seen['methods']['D'])
            tally.update(originals=len(r['native']), photos=1,
                         budget_disagrees=int(seen['methods']['C'] != seen['methods']['D']))
        times = np.array([r['elapsed_ms'] for r in relevant])
        info = dict(selection=dict(tally), selection_p50_p95_p99_ms=np.percentile(times,[50,95,99]),
                    selection_total_s=times.sum()/1000)
        orig = [r for r in source if r['dataset'] == name]
        if orig:
            latency = np.array([r['including_crops_ms'] for r in orig])
            info.update(calls=3*len(orig), measured_s=latency.sum()/1000,
                        crops_with_preprocessing_p50_p95_p99_max_ms=np.percentile(latency,[50,95,99,100]),
                        allocation_max_mib=max(r['allocated'] for r in orig)/2**20,
                        reserved_max_mib=max(r['reserved'] for r in orig)/2**20,
                        rss_sampled_max_mib=max(r['rss'] for r in orig)/2**20)
        out[name] = info
    return out


def gate(total, geo):
    tests = {}
    for key in ('cnr_center','epfl_all'):
        a, _, c, d = (total[key][m] for m in METHODS)
        x, y, z = (v['positions'] for v in (a,c,d))
        tests[key] = dict(positive_eligible=y['extra'] > 0,
                          precision90=y['extra'] > 0 and 10*y['extra_hit'] >= 9*y['extra'],
                          mae_lower=c['absolute'] < a['absolute'], f1_better=y['f1'] > x['f1'],
                          complete_kept=y['joint'] >= x['joint'],
                          as_many_extra_hits_as_score=y['extra_hit'] >= z['extra_hit'])
    base = geo['A']['all']
    for mode in ('all', 'both'):
        test = geo['C'][mode]
        tests['tri_'+mode] = dict(
            matched_mae_not_worse=test['mapped']['absolute'] <= base['mapped']['absolute'],
            complete_kept=test['account']['exact_locations'] >= base['account']['exact_locations'])
    return dict(checks=tests,
                extension_allowed=all(all(v.values()) for v in tests.values()),
                strictly_more_hits_than_same_budget=all(total[k]['C']['positions']['extra_hit'] >
                                     total[k]['D']['positions']['extra_hit'] for k in ('cnr_center','epfl_all')),
                actual_facility_count=None, global_car_identity=None)


def main():
    start = timer()
    data, seal = verify()
    from three import grade
    from rate import evaluate
    raw = load()
    timing = benchmark(data['photos'],raw)
    total, parts = evaluate(data['photos'])
    geo = grade(data['tri'],seal)
    sync = {name:read_json(LAB/(name+'.json')) for name in ('startup','startup-hot')
            if (LAB/(name+'.json')).exists()}
    output = dict(base='cdedae2a1975b4d5d15ede251e5869da486a9e43', protocol='6212583',
              detector=read_json(LOCK)['meta'], seal=digest(STAMP), unlabelled=seal, time=timing,
              replay=sync, totals=total, groups=parts, occupancy=geo, outcome=gate(total,geo),
              grading_code=hashes('rate.py','three.py','evaluate.py'))
    write_json(LAB/'metrics.json', output)
    print('Eligibility:', output['outcome']['extension_allowed'])
    for name in METHODS:
        print(name, [(k,round(v['mapped']['mae'],4),v['account']['exact_locations'],v['added'],
                    v['different_photo_places']) for k,v in geo[name].items()], flush=True)
    print('Scoring seconds', round(timer()-start, 2))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    main()
