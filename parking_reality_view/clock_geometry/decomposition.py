"""Post-hoc diagnostics. Human slot coordinates are used solely to score fixed predictions."""
from collections import Counter, defaultdict
from itertools import product
from time import perf_counter
import numpy as np

from base import OUT, sha, dump, read
from parking_groups import GROUPS
from parking_infer import OUTFILE
from parking_score import metrics, match, load, VIEWS, kind


def components(active,edges):
    # By construction these are cliques. Fail loudly on an invalid component.
    nodes = {tuple(i): {tuple(i)} for i in active}
    for i,j in edges:
        x,y=tuple(i),tuple(j)
        nodes[x].add(y)
        nodes[y].add(x)
    rest=set(nodes)
    while rest:
        comp=nodes[next(iter(rest))]
        if not all(nodes[n]==comp for n in comp):
            raise ValueError('Incorrect closure')
        if len(comp)!=len(set(x[0] for x in comp)):raise ValueError('Two nodes from one view')
        rest-=comp
        yield comp


def split(row, refs, mapping, mode):
    """A signed identity for the discrepancy, not an oracle deployed as a replacement."""
    occupied=set(k for ref in refs for k,on in ref.items() if on)
    predicted=set()
    groups=0; outside=0; separate=0; repeated=0; valid=0
    edges=row[mode]['edges'] if mode!='local' else []
    for component in components(row['active'],edges):
        codes=[mapping[c][i] for c,i in component if i in mapping[c]]
        visible=set(codes)
        groups+=1
        predicted.update(visible)
        outside+=int(not visible)
        valid+=len(codes)
        separate+=max(0,len(visible)-1)
        repeated+=len(codes)-len(visible)
    duplicate=valid-len(predicted)-repeated
    free=len(predicted-occupied)
    missing=len(occupied-predicted)
    target=len(occupied)
    total=row['local'] if mode=='local' else row[mode]['count']
    assert groups==total
    assert total-target==outside+duplicate+free-missing-separate
    return dict(total=total,truth=target,unknown_only=outside,known_count=groups-outside,
                missed_occupied=missing,seen_on_free=free,remaining_duplicates=duplicate,
                correct_collapse=repeated,collapsed_different=separate,unlocated_raw=row['local']-valid,
                unverified_collapse=row['local']-valid-outside,
                exact_locations=int(not (duplicate or free or missing or separate)),
                wrong_at_exact=int(total==target and (missing+free+separate+duplicate)>0))


def ledger(table,labels,mapper):
    per=defaultdict(list)
    for r in table:
        keys=[(c,r['day'],t) for c,t in zip(r['cameras'],r['minutes'])]
        if any(key not in labels for key in keys):continue
        refs=[labels[k] for k in keys]
        for mode in ('local','weak','guarded'):
            s=split(r,refs,mapper,mode)
            per[mode].append(s)
    summary={}
    for name,records in per.items():
        totals=Counter()
        for r in records:totals.update(r)
        error=metrics([r['known_count'] for r in records],[r['truth'] for r in records])
        summary[name]=dict(n=len(records),totals=dict(totals),
               means={k:v/len(records) for k,v in totals.items()},matched_domain_diagnostic=error)
    return summary


def profile(data, mapper):
    from parking_groups import align_times
    lookup=defaultdict(dict)
    for n,rows in data['cameras'].items():
        for r in rows['frames']:
            if r['day'] in data['test_days']:
                lookup[int(n),r['day']][r['minute']]={i for i,j in r['hits']}
    groups=defaultdict(Counter)
    for edge in data['links']:
        c,i=edge['a'];d,j=edge['b']
        label=kind(mapper[c].get(i),mapper[d].get(j))
        tag=('guarded' if edge['guarded'] else 'weak_only')+'_'+label
        counts=Counter()
        for date in data['test_days']:
            p,q=lookup[c,date],lookup[d,date]
            # A two-view comparison with the same five-minute budget and no photograph reuse.
            used0=set();used1=set()
            for diff,t,u in sorted((abs(t-u),t,u) for t,u in product(p,q) if abs(t-u)<=5):
                if t in used0 or u in used1:continue
                used0.add(t);used1.add(u)
                a=i in p[t];b=j in q[u]
                counts.update(n=1,both=int(a and b),either=int(a or b),agree=int(a==b))
        counts.update(edges=1,scored=int(counts['n']>0),with_positive=int(counts['either']>0))
        groups[tag].update(counts)
    return {k:dict(values=dict(v),agreement=v['agree']/v['n'] if v['n'] else None,
                  iou=v['both']/v['either'] if v['either'] else None) for k,v in groups.items()}


def facts():
    if sha(OUT/OUTFILE)!=read('parking-seal.json')['output']:
        raise ValueError('Sealed location changed')
    if sha(OUT/GROUPS)!=read('parking-groups-seal.json')['seal']:
        raise ValueError('Sealed grouping changed')
    data=read(OUTFILE)
    patches,labels=load()
    mapping={c:match(data['cameras'][str(c)]['centers'],patches[c])[0] for c in VIEWS}
    return data,labels,mapping


if __name__=='__main__':
    t=perf_counter()
    data,labels,mapping=facts()
    parts=ledger(read(GROUPS)['table'],labels,mapping)
    unseen=profile(data,mapping)
    for name,row in parts.items():
        print(name, {k:round(v,3) for k,v in row['means'].items()},
              'matched_only_mae',round(row['matched_domain_diagnostic']['mae'],3))
    for k,s in unseen.items():print(k,s)
    dump('decomposition.json',dict(terms=parts,coactivity=unseen,seconds=perf_counter()-t))
