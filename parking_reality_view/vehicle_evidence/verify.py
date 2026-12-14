"""Fence all post-scoring. Check the frozen code, inputs and every saved prediction."""
import hashlib
from collections import Counter
from itertools import combinations

import numpy as np

from inputs import (EXPECTED, NAMES, PARAMS, ROOT, SPLITS, ZIP, digest, read_json,
                    source_hashes)
from registration import maps


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError('Record hash mismatch: '+path.name)
    return read_json(path)


def open_seal():
    seal = read_json(ROOT/'seal.json')
    config = checked(ROOT/'inputs.json', seal['input_hash'])
    inventory = checked(ROOT/'inventory.json', seal['inventory_hash'])
    if config != seal['config'] or config['code'] != source_hashes() or config['params'] != PARAMS:
        raise ValueError('Incorrect inference parameters or changed source files')
    if not (config['weight_sha256'] == EXPECTED and
            config['archive'] == inventory['archive_sha256'] == digest(ZIP)):
        raise ValueError('Invalid data identity')
    if len(seal['records']) != 259:
        raise ValueError('Incomplete inference')
    rows = []
    for name, expected in seal['records'].items():
        r = checked(ROOT/'predictions'/name, expected)
        if hashlib.sha256(r['key'].encode()).hexdigest()+'.json' != name:
            raise ValueError('Incorrect key')
        check_row(r)
        rows.append(r)
    keys = [r['key'] for r in rows]
    if Counter(k.split('/')[0] for k in keys) != dict(zip(SPLITS, [112, 30, 117])) or len(set(keys)) != len(keys):
        raise ValueError('Incomplete or duplicated input')
    return seal, inventory, rows


def check_row(r):
    for source in [*r['references'].values(), *r['cameras']]:
        boxes = np.array(source['coords']).reshape(-1, 4)
        w, h = source['size']
        if (len(boxes) != len(source['scores']) or len(boxes) != len(source['types']) or
                not np.isfinite(boxes).all() or (boxes[:, :2] > boxes[:, 2:]).any() or
                (boxes < -.01).any() or (boxes > np.array([w, h, w, h])+.01).any() or
                any(i not in PARAMS['classes'] for i in source['types']) or
                any(s < PARAMS['conf'] for s in source['scores'])):
            raise ValueError('Invalid detection')
    expected = [(v, k) for v, cam in enumerate(r['cameras']) for k in range(len(cam['coords']))]
    supported = maps(r['registration'])
    for mode in NAMES[3:]:
        policy = r['policies'][mode]
        if sorted(tuple(key) for g in policy['groups'] for key in g) != expected:
            raise ValueError('Missing or re-used detection')
        if len(policy['groups']) != len(policy['positions']):
            raise ValueError('Presentation position count differs')
        ambiguous = {tuple(key) for key in policy['ambiguous']}
        for g in policy['groups']:
            ids = [v for v, _ in g]
            if not 1 <= len(ids) <= (1 if mode == 'sum3' else 3):
                raise ValueError('Group size')
            if len(g) > 1 and ambiguous.intersection(map(tuple, g)):
                raise ValueError('Unresolved observations must stay separate')
            if len(ids) != len(set(ids)) or any((a, b) not in supported for a, b in combinations(ids, 2)):
                raise ValueError('Same-view or unsupported merge')


if __name__ == '__main__':
    _, _, records = open_seal()
    print('Verified:', len(records), '| SHA256', digest(ROOT/'seal.json'))
