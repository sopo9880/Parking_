"""Audit what different physical cameras contribute to frozen method C. No new detections."""
from collections import Counter, defaultdict

from project import CNR, LAB, digest, hashes, read_json, write_json
from decisions import (SUBSETS, STAMP, archives, compare_local, lookup, normalized,
                       selected, tick, verify)
from parking_refs import load, match
from cars import instances, CarCheck


def label_relation(first, second):
    if first is None or second is None:
        return 'unverified'
    return 'same' if first == second else 'different'


def partition(active, graph):
    """Rebuild components independently from sealed active sets."""
    groups = set()
    for x in active:
        block = frozenset(({x} | set(graph.get(x, ()))) & active)
        assert all((({y} | set(graph.get(y, ()))) & active) == block for y in block)
        assert len(block) == len({c for c, i in block})
        groups.add(block)
    assert sum(map(len, groups)) == len(active)
    return sorted(groups, key=sorted)


def group_contributions(main, extras, graph, mapping, target):
    """Decompose newly visible clusters vs extra members of pre-existing clusters."""
    base = {mapping[x] for x in main if x in mapping}
    alone = set()
    terms = Counter()
    for block in partition(main | extras, graph):
        if not (block & extras):
            continue
        old = block & main
        terms['joined_reference'] += len(block & extras) if old else 0
        terms['formed_new'] += int(not old)
        codes = {mapping[x] for x in block if x in mapping}
        if not old:
            if not codes:
                terms['unmapped'] += 1
            elif len(codes) > 1:
                terms['multiple_codes'] += 1
            else:
                code = next(iter(codes))
                if code not in target:
                    terms['free'] += 1
                elif code in base:
                    terms['already_seen'] += 1
                elif code in alone:
                    terms['repeat_within_additions'] += 1
                else:
                    terms['newly_covered'] += 1
                    alone.add(code)
        elif codes and not any(x in mapping for x in old):
            terms['now_mapped'] += 1
    assert terms['formed_new'] == sum(terms[x] for x in ('unmapped','multiple_codes','free',
                                  'already_seen','repeat_within_additions','newly_covered'))
    return terms


def car_status(data, raw, positions, patches):
    refs = instances(CNR.parent)
    output = {}
    tally = Counter()
    for row in data['photos']:
        if row['dataset'] != 'cnr':
            continue
        key = tick(row['key'])
        cam = key[0]
        added = normalized(selected(row['evidence'], 'C'))
        if not len(added):
            continue
        main = raw['full'][key]
        audit = CarCheck(refs.get(key), main, added, patches[cam])
        _, checks = audit.assess(range(len(added)))
        tally.update(checks.values())
        local = compare_local(positions[cam],main,added)
        for slot, box in local['more']:
            output[key,slot] = checks[box]
    return output, tally


def temporal_control(records, graphs):
    """Hypothetical other-day support, not an inference or re-selection step."""
    total = Counter()
    distinct = defaultdict(list)
    by_views = defaultdict(list)
    for views, day, keys, old, extra in records:
        by_views[views].append((day, old | extra))
    for views, day, keys, old, extra in records:
        for x in extra:
            graph = graphs[views]
            peers = graph.get(x, set())
            if not peers:
                total['no_link'] += 1
                continue
            other = [bool(peers & active) for d, active in by_views[views] if d != day]
            if not other:
                total['no_other_day'] += 1
                continue
            real = int(bool(peers & (old|extra)))
            control = sum(other)/len(other)
            total.update(tested=1, real=real, control=control, pairs=len(other),
                         individual_hits=sum(other))
            distinct[keys[x[0]],x[1]].append((real,control))
    # Within a photo-place, first average across camera configurations, then weight each such place equally.
    result = dict(total)
    result['distinct'] = len(distinct)
    for j, field in enumerate(('matched_fraction','other_day_fraction')):
        result[field] = sum(sum(z[j] for z in r)/len(r) for r in distinct.values())/len(distinct) if distinct else None
    return result


def main():
    data, seal = verify()
    raw, prev, pos, _, graphs, table, _ = archives()
    if prev != seal['prior']:
        raise ValueError('Different source model')
    metrics = read_json(LAB/'metrics.json')
    assert digest(STAMP) == metrics['seal']
    occ = metrics['occupancy']
    patches, labels = load()
    mapped = {c:match(pts,patches[c]) for c,pts in pos.items()}
    regular, strict = [{(c,j):p for c,v in mapped.items() for j,p in v[q].items()} for q in (0,1)]
    cars, tally = car_status(data, raw, pos, patches)
    assert tally['found']==metrics['totals']['cnr_center']['C']['positions']['extra_hit']
    unique = defaultdict(set)
    edges = defaultdict(dict)
    contributions = defaultdict(Counter)
    instances_by_side = defaultdict(Counter)
    novel = defaultdict(Counter)
    peer_slots = defaultdict(set)
    sequence = []
    for idx, record in enumerate(table):
        keys = lookup(record)
        if set(keys.values())-labels.keys():
            continue
        views = tuple(record['cameras'])
        graph = graphs['standard'][views]
        primary = {tuple(v) for v in record['active']}
        target = {p for k in keys.values() for p,on in labels[k].items() if on}
        saved = data['tri']['C']['scenarios'][idx]
        prior_total = record['guarded']['count']
        assert len(partition(primary, graph))==prior_total
        proposals = {tuple(v) for v in saved['more']['all']}
        sequence.append((views, record['day'], keys, primary, proposals))
        for side in SUBSETS:
            more = {tuple(v) for v in saved['more'][side]}
            stats = group_contributions(primary, more, graph, regular, target)
            assert prior_total + stats['formed_new'] == saved['counts'][side]
            contributions[side].update(stats)
            for block in partition(primary | more,graph):
                if not block & primary:
                    ref = tuple(sorted((keys[c],i) for c,i in block))
                    novel[side][ref] += 1
                    for c,i in block:
                        if (c,i) in regular:
                            peer_slots[side].add(regular[c,i])
            for x in more:
                c, slot = x
                ref = (keys[c],slot)
                unique[side].add(ref)
                instances_by_side[side][cars[ref]] += 1
                for y in graph.get(x,set()) & (primary|proposals):
                    d, j = y
                    dt = keys[d][2]-keys[c][2]
                    if side == 'direct' and y not in primary:
                        continue
                    if side == 'both_past' and dt>0:
                        continue
                    link = tuple(sorted((ref,(keys[d],j))))
                    desc = dict(general=label_relation(regular.get(x),regular.get(y)),
                                strict=label_relation(strict.get(x),strict.get(y)),
                                same_minute=int(dt==0), primary_peer=int(y in primary))
                    assert edges[side].setdefault(link,desc) == desc
    summary = {}
    for side in SUBSETS:
        seen = unique[side]
        common = occ['C'][side]
        assert len(seen) == common['different_photo_places']
        assert sum(instances_by_side[side].values()) == common['added']
        assert common['account']['total']-occ['A']['all']['account']['total'] == contributions[side]['formed_new']
        pair = edges[side]
        statuses = Counter(cars[r] for r in seen)
        links = {k:dict(Counter(v[k] for v in pair.values())) for k in ('general','strict')}
        assert sum(novel[side].values())==contributions[side]['formed_new']
        independent=dict(distinct_inputs=len(novel[side]),distinct_mapped_codes=len(peer_slots[side]),
                         max_reuses=max(novel[side].values(),default=0),
                         size=dict(Counter(map(len,novel[side]))),
                         minute_spread=dict(Counter(max(k[2] for k,i in q)-min(k[2] for k,i in q)
                                                      for q in novel[side])))
        summary[side] = dict(inclusions=instances_by_side[side], distinct=stats_for_places(seen,labels,regular),
                             distinct_groups=independent,car_refs=statuses, new_groups=contributions[side],
                             pairs=dict(count=len(pair), same_minute=sum(v['same_minute'] for v in pair.values()),
                                        primary_peer=sum(v['primary_peer'] for v in pair.values()),**links))
    compare = temporal_control(sequence, graphs['standard'])
    assert compare['real']<=occ['C']['both']['added']<=compare['real']+compare.get('no_other_day',0)
    assert compare['tested']+compare['no_link']+compare.get('no_other_day',0) == occ['C']['all']['added']
    out = dict(post_hoc=True, primary='C', reference=digest(STAMP), triples=len(sequence),
               views=len({r[0] for r in sequence}), total_photo_refs=tally, other_days=compare,
               sides=summary, code=hashes('peers.py','PEERS_ko.md','../view_witness/cars.py'))
    write_json(LAB/'peers.json',out)
    print('Physical views',len(sequence), compare)
    for name,r in summary.items():
        print(name,r['car_refs'],r['distinct_groups'])


def stats_for_places(seen, labels, mapping):
    outcomes = Counter()
    for k,i in seen:
        label = mapping.get((k[0],i))
        marked = labels[k].get(label)
        outcomes['unmapped' if marked is None else 'occupied' if marked else 'free']+=1
    return outcomes


if __name__ == '__main__':
    main()
