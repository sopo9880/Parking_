"""Create local additions and three-view position proposals, without annotations."""
from collections import Counter
import sys
from time import perf_counter as timer

import numpy as np

from project import BASE, LAB, METHODS, digest, hashes, panels, prepare, read_json, write_json
from acquire import LOCK, load
from preserve import matrix, proposals, selected
from inputs import ROOT, photos
from verify import open_seal
sys.path.insert(0, str(BASE))
from view_witness.predict import archives, lookup
from witness import compare_local, nodes, decide, active_groups

PRIVATE = LAB/'decisions-local.json'
STAMP = LAB/'decisions-seal.json'
CODE = ('decisions.py', 'preserve.py', '../vehicle_evidence/fuse.py', '../vehicle_evidence/verify.py',
        '../view_witness/record.py', '../view_witness/witness.py', '../view_witness/predict.py',
        '../clock_geometry/parking_groups.py', '../clock_geometry/parking_infer.py')
SUBSETS = dict(all='B', direct='C', both='D', both_past='Dpast')


def collect():
    records = load()
    _, _, saved = open_seal()
    if digest(ROOT/'seal.json') != 'faedcef86bb039159b99f5742b3da57c4ea2d75711a081ba3d691b76701f6027':
        raise ValueError('Expected NDISPark parent seal')
    for (key, _, original), r in zip(photos(), saved, strict=True):
        if key != r['key']:
            raise ValueError('Changed order')
        def convert(camera):
            return np.column_stack([np.array(camera['coords']).reshape(-1, 4),
                                   camera['scores'],camera['types']]).tolist()
        _, layout = panels(original, key)
        if [list(x[2:]) for x in layout] != r['registration']['sizes']:
            raise ValueError('Different section sizes')
        size = r['references']['native']['size']
        records.append(dict(dataset='ndis', key=key, size=size, layout=layout,
                            native=convert(r['references']['native']),
                            crops=[convert(c) for c in r['cameras']]))
    return records


def tick(key):
    cam, day, minute = key.split('/')
    return int(cam), day, int(minute)


def one_photo(row):
    t = timer()
    measured = proposals(row['size'], row['native'], row['crops'], row['layout'])
    return dict(dataset=row['dataset'],key=row['key'],size=row['size'],native=row['native'],
                evidence=measured,elapsed_ms=1000*(timer()-t))


def normalized(x):
    b = matrix(x).copy()
    b[:, :4] /= [1000, 750, 1000, 750]
    return b


def bundles(decisions):
    # The inputs to the previous publication are the direct detector archive and
    # position correspondence learned from earlier dates. No scoring module is imported.
    raw, parent, locations, freq, graph, table, test = archives()
    by = {tick(r['key']):r for r in decisions if r['dataset'] == 'cnr'}
    if set(by) != {k for k in raw['full'] if k[1] in test}:
        raise ValueError('Mismatched CNR evaluation frame keys')
    result = {}
    for mode in METHODS:
        local = {}
        t = timer()
        for k, row in by.items():
            if not np.allclose(normalized(row['native']), matrix(raw['full'][k]), rtol=0, atol=1e-14):
                raise ValueError('Normalized original changed')
            add = normalized(selected(row['evidence'], mode))
            local[k] = compare_local(locations[k[0]], raw['full'][k], add)
        time_single = timer()-t
        t = timer()
        audit = Counter()
        for r in local.values():
            audit.update(r['audit'])
        scenarios = []
        for record in table:
            views = tuple(record['cameras'])
            g = graph['standard'][views]
            frames = {c: local[k] for c, k in lookup(record).items()}
            clock = dict(zip(views, record['minutes'], strict=True))
            signals = decide(frames, g, clock, freq)
            original = nodes(frames, 'direct')
            if original != set(map(tuple, record['active'])):
                raise ValueError('Changed primary position assignments')
            counts = {name:active_groups(original | signals[choice],g)['count']
                      for name, choice in SUBSETS.items()}
            if counts['direct'] != record['guarded']['count']:
                raise ValueError('Direct witness cannot create a distinct group')
            scenarios.append(dict(counts=counts, more={k: sorted(signals[v]) for k,v in SUBSETS.items()}))
        result[mode] = dict(scenarios=scenarios, timings_s=[time_single, timer()-t], audit=dict(audit))
    return result, parent


def verify():
    lock = read_json(STAMP)
    if (hashes(*CODE) != lock['code'] or digest(LOCK) != lock['detector'] or
            digest(ROOT/'seal.json') != lock['ndis'] or digest(PRIVATE) != lock['results']):
        raise ValueError('Changed frozen assets')
    return read_json(PRIVATE), lock


def main():
    prepare()
    if STAMP.exists():
        print('Already sealed', verify()[1]['results'])
        return
    sources = collect()
    output = [one_photo(r) for r in sources]
    triple, prior = bundles(output)
    write_json(PRIVATE, dict(photos=output, tri=triple))
    write_json(STAMP, dict(code=hashes(*CODE), prior=prior, detector=digest(LOCK),
                           ndis=digest(ROOT/'seal.json'), results=digest(PRIVATE)))
    print('Sealed', len(output), 'frames and', len(triple['A']['scenarios']), 'triples', digest(STAMP))


if __name__ == '__main__':
    main()
