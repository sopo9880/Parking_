"""Score the unchanged sealed decisions against two separate annotation types."""
import argparse
from pathlib import Path
from collections import Counter, defaultdict
from time import perf_counter
from record import LAB, program, write, read, prepare
from predict import load_locked, DIRECTIONS, GRAPHS, lookup
from witness import nodes, POLICIES, active_groups
from cars import CarCheck, instances, counts
from decomposition import split
from parking_refs import match, load
from parking_detect import DEFAULT


def offset(c,x,ref):
    e=x-ref
    c.update(n=1,signed=e,abs=abs(e),sq=e*e,exact=int(not e))


def statistic(c):
    n=c['n']
    if not n:return None
    return dict(c,mae=c['abs']/n,rmse=(c['sq']/n)**.5)


def presence(record,active,group,labels,mapping):
    r=dict(active=active,local=len(active),graph=group)
    return split(r,[labels[key] for key in lookup(record).values()],mapping,'graph')


def codes(active,mapping):
    return {mapping[c][i] for c,i in active if i in mapping[c]}


def causes(keys, labels, reverse, observations, mapping, added, car, first, diag):
    occupied = {p for k in keys.values() for p,v in labels[k].items() if v}
    unseen = occupied-codes(observations,mapping)
    assert len(unseen)==first['missed_occupied']
    local, direct, cross = [codes(added[q],mapping) for q in ('B','C','D')]
    # Across different photos, the patch labels may not agree for a given number.
    rank = ('unique_hit','contested_hit','unique_miss','contested_miss','no_center','no_file')
    for p in unseen:
        visible = [k for k in keys.values() if labels[k].get(p)]
        automatic = [k for k in visible if p in reverse[k[0]]]
        evidence = [car[k].support(p) for k in visible]
        cat = min(evidence,key=rank.index)
        if p in direct:
            cause='C'
        elif p in cross:
            cause='D_alone'
        elif p in local:
            cause='B_alone'
        elif automatic:
            cause='no_secondary'
        else:
            cause='no_automatic_position'
        diag['cases'][cause]+=1
        diag['car'][cat]+=1
        diag['cross'][cause+' / '+cat]+=1
        diag['exposure']['occupied_views']+=len(visible)
        diag['exposure']['has_automatic_position_on_occupied']+=int(bool(automatic))
        diag['exposure']['only_one_occupied_view']+=int(len(visible)==1)
        diag['exposure']['no_automatic_position_in_any_view']+=int(not any(p in reverse[c] for c in keys))
        diag['exposure']['can_be_marked_by_B_but_no_occupied_view_mapped']+=int(p in local and not automatic)


def position_grade(record, active, graph, labels, mapping, selected):
    base={}
    result={}
    for m in POLICIES:
        key=frozenset(selected[m])
        full=active|key
        if key not in base:
            group=active_groups(full,graph)
            base[key]=presence(record,full,group,labels,mapping)
        result[m]=base[key]
    assert result['A']['total']==result['C']['total']==result['Cpast']['total']
    return result


def inventory(main,aux,source,cars,patches,photos):
    tests={}
    for key in photos:
        tests[key]=CarCheck(cars.get(key),source[main][key],source[aux][key],patches[key[0]])
    pooled=Counter()
    for t in tests.values():
        pooled.update(t.assess([])[0])
    if main=='full':
        assert (pooled['rated'],pooled['truth'],pooled['submitted'],pooled['tp'])==(1407,35999,33368,32015)
    return tests,counts(pooled)


def witnesses(chosen, graph, keys, active, offered, flags, mapping, labels, tallies):
    for u in chosen:
        cam,i=u
        partners=graph[u]&(active|offered)
        assert partners
        delta=[keys[v][2]-keys[cam][2] for v,_ in partners]
        case=('equal' if 0 in delta else 'past' if min(delta)<0 else 'future_only')
        src=('direct' if partners&active else 'both_aux')
        tag=flags[u]
        t=tallies[src]
        t[tag]+=1
        t['total']+=1
        t['time_'+case]+=1
        t['found_'+case]+=int(tag=='found')
        t['two_peers']+=int(len(partners)==2)
        code=mapping[cam].get(i)
        target=keys[cam]
        if code is None or target not in labels:
            t['unplaced']+=1
        else:
            same=[keys[v] for v,j in partners if mapping[v].get(j)==code and keys[v] in labels]
            on=labels[target][code]
            t['on' if on else 'off']+=1
            t['both_on']+=int(on and any(labels[k][code] for k in same))
            t['partner_same_code']+=int(bool(same))
            t['car_and_occupied']+=int(tag=='found' and on)


def evaluate(matches,policy,tests,table,graphs,labels,mapping):
    m=POLICIES
    stats=defaultdict(Counter)
    days=defaultdict(Counter)
    inside=defaultdict(Counter)
    repeat=defaultdict(Counter)
    same=defaultdict(Counter)
    cars=defaultdict(Counter)
    cams=defaultdict(Counter)
    distinct={k:defaultdict(set) for k in m}
    reverse={v:{j:i for i,j in pairs.items()} for v,pairs in mapping.items()}
    diag=defaultdict(Counter)
    picked=defaultdict(Counter)
    for r,stored in zip(table,policy,strict=True):
        keys=lookup(r)
        graph=graphs[tuple(r['cameras'])]
        f={c:matches[k] for c,k in keys.items()}
        direct=nodes(f,'direct')
        more=nodes(f,'more')
        selected={q:{tuple(t) for t in stored[q]} for q in m}
        assert selected['B']==more and selected['C']<=selected['D']<=more
        flags={}
        for c,k in keys.items():
            loc_to_alt=dict(f[c]['more'])
            test=tests[k]
            for q in m:
                tags={i:loc_to_alt[i] for v,i in selected[q] if v==c}
                hits,info=test.assess(tags.values())
                cars[q].update(hits)
                cams[c,q].update(hits)
                distinct[q][k].update(tags.values())
                if q=='D':
                    flags.update({(c,i):info[j] for i,j in tags.items()})
        witnesses(selected['D'],graph,keys,direct,more,flags,mapping,labels,picked)
        if not all(k in labels for k in keys.values()):continue
        results=position_grade(r,direct,graph,labels,mapping,selected)
        a=results['A']
        causes(keys,labels,reverse,direct,mapping,selected,tests,a,diag)
        for q,t in results.items():
            stats[q].update(t)
            offset(inside[q],t['known_count'],t['truth'])
            offset(days[q,r['day']],t['known_count'],t['truth'])
            offset(repeat[q],t['total'],t['truth'])
            d=abs(t['known_count']-t['truth'])-abs(a['known_count']-a['truth'])
            inside[q].update(improved=int(d<0),worse=int(d>0),
                      altered=int(t['known_count']!=a['known_count']),
                      list_gained=int(t['exact_locations'] and not a['exact_locations']),
                      list_lost=int(a['exact_locations'] and not t['exact_locations']))
            if r['span']==0:
                offset(same[q],t['known_count'],t['truth'])
    results={}
    for q in m:
        t=Counter()
        for k,ids in distinct[q].items():
            t.update(tests[k].assess(ids)[0])
        results[q]=dict(photos=counts(cars[q]),de_repeated=counts(t),
                       by_camera=[counts(cams[c,q]) for c in sorted(mapping)],
                       locations=dict(stats[q]),assigned=statistic(inside[q]),all=statistic(repeat[q]),
                       daily_assigned=[statistic(days[q,d]) for d in sorted({r['day'] for r in table})],
                       equal_minute=statistic(same[q]))
        assert cars[q]['requested']==cars[q]['admitted']+cars[q]['outside']+cars[q]['proposal_missing_file']
        assert inside[q]['n']==4571
    assert sum(diag['cases'].values())==stats['A']['missed_occupied']
    assert sum(picked[k]['total'] for k in picked)==cars['D']['requested']==cars['E']['requested']
    return dict(policies=results,barriers=dict(diag),detailed_support=dict(picked))


def gate(results):
    p=results['policies']
    a,d,e=p['A'],p['D'],p['E']
    checks=dict(recall=d['photos']['recall']>a['photos']['recall'],
              precision=d['photos']['precision']>=a['photos']['precision'],
              exact_locations=d['locations']['exact_locations']>a['locations']['exact_locations'],
              assigned_mae=d['assigned']['abs']<=a['assigned']['abs'],
              no_more_empty=d['locations']['seen_on_free']<=a['locations']['seen_on_free'],
              no_more_collapse=d['locations']['collapsed_different']<=a['locations']['collapsed_different'],
              more_new_matches=d['photos'].get('found',0)>e['photos'].get('found',0))
    return dict(tests=checks,passed=all(checks.values()))


def run(directory):
    start=perf_counter()
    output,inputs,proof=load_locked()
    source,_,positions,h,graphs,table,test=inputs
    patches,labels=load()
    cars=instances(directory)
    mapper={v:match(x,patches[v])[0] for v,x in positions.items()}
    results={}
    for main,aux in DIRECTIONS:
        matches={tuple(r['key']):r for r in output[main]['photos']}
        tests,base=inventory(main,aux,source,cars,patches,matches)
        results[main]=dict(all_test_photos=base)
        for g in GRAPHS:
            r=evaluate(matches,output[main]['decisions'][g],tests,table,graphs[g],labels,mapper)
            if g=='standard' and main=='full':
                a=r['policies']['A']
                assert a['locations']['missed_occupied']==22225 and a['locations']['remaining_duplicates']==11080
            results[main][g]=dict(**r,gate=gate(r))
            print(main,g,dict(r['barriers']['cases']),flush=True)
            for q,v in r['policies'].items():
                p=v['photos']
                l=v['locations']
                print(q,p['requested'],p['admitted'],p.get('found',0),round(p['precision'],5),
                    round(p['recall'],5),l['missed_occupied'],l['seen_on_free'],l['exact_locations'],
                    round(v['assigned']['mae'],4),flush=True)
    write(LAB/'results.json',dict(sealed=proof['sealed'],by_input=results,seconds=perf_counter()-start,
          scoring_code=program('cars.py','grade.py','BREAKDOWN_ko.md')))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser()
    p.add_argument('--meta',type=Path,default=DEFAULT.parent)
    run(p.parse_args().meta)
