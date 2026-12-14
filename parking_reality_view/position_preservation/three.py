"""Post-seal CNRPark-EXT coverage and error accounting on actual camera triples."""
from collections import Counter
from itertools import product

import numpy as np

from project import METHODS
from decisions import SUBSETS, archives, lookup
from decomposition import split
from parking_refs import load, match
from witness import active_groups
from measure import count_metrics


def summarize(rows):
    cols = Counter()
    for r in rows:
        cols.update(r)
    def evaluate(field):
        return count_metrics([r[field] for r in rows], [r['truth'] for r in rows])
    return dict(account=dict(cols), mapped=evaluate('known_count'), raw=evaluate('total'))


def grade(source, seal):
    _, old, positions, _, graphs, table, _ = archives()
    if old != seal['prior']:
        raise ValueError('Stored position model changed')
    places, labels = load()
    mapping = {v:match(x,places[v])[0] for v,x in positions.items()}
    measured = {(m, side): [] for m, side in product(METHODS, SUBSETS)}
    distinct = {key: set() for key in measured}
    touched = {key: 0 for key in measured}
    for index, r in enumerate(table):
        cameras = tuple(r['cameras'])
        graph = graphs['standard'][cameras]
        keys = lookup(r)
        if set(keys.values())-labels.keys():
            continue
        refs = [labels[k] for k in keys.values()]
        original = {tuple(x) for x in r['active']}
        checked = {}
        for m, side in measured:
            evidence = source[m]['scenarios'][index]
            extra = {tuple(x) for x in evidence['more'][side]}
            assert not (original & extra)
            touched[m,side] += len(extra)
            for cam, slot in extra:
                distinct[m,side].add((keys[cam],slot))
            mark = frozenset(extra)
            if mark not in checked:
                active = original | extra
                state = active_groups(active, graph)
                row = dict(active=active, local=len(active), graph=state)
                checked[mark] = split(row, refs, mapping, 'graph')
            z = checked[mark]
            assert evidence['counts'][side] == z['total']
            measured[m,side].append(z)
    base = measured['A','all']
    assert (len(base), sum(r['exact_locations'] for r in base), sum(r['missed_occupied'] for r in base),
            sum(r['remaining_duplicates'] for r in base)) == (4571,730,22225,11080)
    result = {}
    for (m, side), cases in measured.items():
        data = summarize(cases)
        delta = Counter()
        for a,b in zip(base,cases,strict=True):
            d = abs(b['known_count']-b['truth'])-abs(a['known_count']-a['truth'])
            delta.update(improved=int(d<0), worse=int(d>0), changed=int(b['known_count'] != a['known_count']),
                         joint_gained=int(b['exact_locations'] and not a['exact_locations']),
                         joint_lost=int(a['exact_locations'] and not b['exact_locations']))
        data.update(changes=dict(delta), added=touched[m, side], different_photo_places=len(distinct[m,side]))
        result.setdefault(m, {})[side] = data
    return result
