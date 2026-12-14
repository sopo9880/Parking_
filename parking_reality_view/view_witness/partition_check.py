"""Recompute totals using independent set partitions, not the running group's union algorithm."""
from collections import Counter
from time import perf_counter

from record import LAB, digest, program, read, write
from predict import lookup, load_locked, GRAPHS, DIRECTIONS
from witness import POLICIES
from parking_refs import load, match


def group_names(neighbors):
    groups={}
    for point,adj in neighbors.items():
        all_nodes=frozenset(adj|{point})
        if point in adj or len({r[0] for r in all_nodes})!=len(all_nodes):
            raise ValueError('Repeated camera')
        if not all(all_nodes==neighbors[p]|{p} for p in all_nodes):
            raise ValueError('Missing direct link')
        groups[point]=min(all_nodes)
    return groups


def group_stats(live,labels,index,roots):
    observed={roots.get(k,k) for k in live}
    known={(roots.get(k,k),index[k]) for k in live if k in index}
    visible={t for _,t in known}
    groups=len(observed)
    official=len({k for k,_ in known})
    missing=len(labels-visible)
    empty=len(visible-labels)
    merged=len(known)-official
    repeated=len(known)-len(visible)
    wrong=missing+empty+merged+repeated
    assert official-len(labels)==empty+repeated-merged-missing
    return (groups,official,missing,empty,merged,repeated,int(not wrong))


def verify_tables():
    start=perf_counter()
    outputs,items,lock=load_locked()
    results=read(LAB/'results.json')
    cross=read(LAB/'cross-check.json')
    assert results['sealed']==cross['sealed']==lock['sealed']
    raw,hashes,pos,hits,graphs,table,dates=items
    patches,labels=load()
    maps={(cam,k):v for cam,x in pos.items() for k,v in match(x,patches[cam])[0].items()}
    n=0
    ledgers={}
    for name,alt in DIRECTIONS:
        records={tuple(r['key']):r for r in outputs[name]['photos']}
        assert len(records)==1420
        ledgers[name]={}
        for layout in GRAPHS:
            stats=results['by_input'][name][layout]['policies']
            frozen=outputs[name]['decisions'][layout]
            partition={views:group_names(rows) for views,rows in graphs[layout].items()}
            checking={q:Counter() for q in POLICIES}
            audit=Counter()
            for row,s in zip(table,frozen,strict=True):
                keys=lookup(row)
                if not all(k in labels for k in keys.values()):continue
                views=tuple(keys)
                index=partition[views]
                g=graphs[layout][views]
                occupied={p for k in keys.values() for p,y in labels[k].items() if y}
                observed={(c,i) for c,k in keys.items() for i,j in records[k]['direct']}
                choices={(c,i) for c,k in keys.items() for i,j in records[k]['more']}
                assert not (choices&observed)
                chosen={q:frozenset(map(tuple,s[q])) for q in POLICIES}
                assert not chosen['A'] and chosen['B']==choices
                for q in ('C','D','Cpast','Dpast','Dsame'):
                    source=observed if q.startswith('C') else observed|choices
                    def supports(p):
                        t=keys[p[0]][-1]
                        lags={keys[y[0]][-1]-t for y in g.get(p,set())&source}
                        return (0 in lags if q=='Dsame' else
                                any(v<=0 for v in lags) if q.endswith('past') else bool(lags))
                    assert chosen[q]=={i for i in choices if supports(i)}
                assert Counter(i for i,j in chosen['D'])==Counter(i for i,j in chosen['E'])
                assert chosen['E']<=choices
                cases={}
                for q in POLICIES:
                    more=chosen[q]
                    if more not in cases:
                        cases[more]=group_stats(observed|more,occupied,maps,index)
                    estimated,known,missed,empty,merged,repeat,complete=cases[more]
                    r=checking[q]
                    r.update(total=estimated,known_count=known,truth=len(occupied),
                             missed_occupied=missed,seen_on_free=empty,collapsed_different=merged,
                             remaining_duplicates=repeat,exact_locations=complete,
                             n=1,abs=abs(known-len(occupied)),sq=(known-len(occupied))**2,
                             exact=int(known==len(occupied)),raw_abs=abs(estimated-len(occupied)))
                    n+=1
                a=cases[chosen['A']]
                for q in ('C','D','E'):
                    t=cases[chosen[q]]
                    if t[0]==a[0] and t[1]!=a[1]:
                        audit[q+'_unchanged_total_but_different_number_with_code']+=1
                    audit[q+'_extra_groups']+=t[0]-a[0]
                    audit[q+'_lost_coverage']+=int(t[2]>a[2])
                assert cases[chosen['C']][0]==a[0]
            for q in POLICIES:
                ref=stats[q]
                for k,value in checking[q].items():
                    if k=='raw_abs':assert ref['all']['abs']==value
                    elif k in ('n','abs','sq','exact'):assert ref['assigned'][k]==value
                    else:assert ref['locations'][k]==value
                assert checking[q]['n']==4571
            ledgers[name][layout]=audit
            print(name,layout,dict(audit),flush=True)
    assert n==4571*len(DIRECTIONS)*len(GRAPHS)*len(POLICIES)
    return dict(total_scored=n,source=lock['sealed'],seconds=perf_counter()-start,
                results=digest(LAB/'results.json'),partition_match=True,graph_checks=ledgers,
                program=program('partition_check.py'))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    result=verify_tables()
    write(LAB/'partition.json',result)
    print('OK',result['total_scored'])
