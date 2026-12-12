"""Score sealed full-frame parking observations, never feed patch coordinates back."""
from collections import Counter, defaultdict
from itertools import combinations
import sys

import numpy as np

from base import OUT, dump, read, sha
from parking_infer import OUTFILE, VIEWS
from parking_groups import GROUPS
from parking_refs import load, match, download, FILES

METHODS=('raw','local','weak','guarded')


def kind(p,q):
    if p is None or q is None:return 'unverified'
    return 'same' if p==q else 'different'


def location_links(connections, cross, names):
    mapped={c:set(t.values()) for c,t in cross.items()}
    possible=sum(len(set(names[a])&set(names[b])) for a,b in combinations(VIEWS,2))
    matched=sum(len(mapped[a]&mapped[b]) for a,b in combinations(VIEWS,2))
    same=different=unknown=0
    for r in connections:
        (a,i),(b,j)=r['a'],r['b']
        key=kind(cross[a].get(i),cross[b].get(j))
        same+=key=='same';different+=key=='different';unknown+=key=='unverified'
    return dict(proposals=len(connections),same=same,different=different,unverified=unknown,
                evaluable_fraction=(same+different)/len(connections) if connections else None,
                same_fraction=same/(same+different) if same+different else None,
                possible_global_pairs=possible,possible_local_pairs=matched,
                fraction_all=same/possible if possible else None,
                fraction_assignable=same/matched if matched else None)


def metrics(p,t):
    y=np.asarray(p)-np.asarray(t)
    return dict(n=len(y),mean_reference=np.mean(t),mean_prediction=np.mean(p),
        mae=np.mean(abs(y)),bias=np.mean(y),rmse=np.sqrt(np.mean(y**2)),exact=np.mean(y==0),
        within_one=np.mean(abs(y)<=1),under=np.mean(y<0),over=np.mean(y>0),max_absolute=max(abs(y)))


def evaluate(daysets):
    values={}
    if not daysets:return {}
    for m in METHODS:
        y=[r[m] for r in daysets]
        target=[r['truth'] for r in daysets]
        values[m]=metrics(y,target)
        if m in ('weak','guarded'):
            categories=Counter()
            for r in daysets:categories.update(r[m+'_edges'])
            values[m].update(reductions=sum(r['local']-r[m] for r in daysets),
                active_links=dict(categories),count_exact_with_wrong_link=sum(
                r[m]==r['truth'] and r[m+'_edges']['different']>0 for r in daysets))
    pairs=[r['local']-r['truth'] for r in daysets]
    bias_pool=dict(local_excess=sum(v>0 for v in pairs),local_deficit=sum(v<0 for v in pairs),
       mean_disputed_positions=np.mean([r['disagreed'] for r in daysets]),
       disputed_sets=sum(r['disagreed']>0 for r in daysets),
       mean_true_duplicate_slots=np.mean([r['truth_duplicates'] for r in daysets]),
       guarded_closer=sum(abs(r['guarded']-r['truth'])<abs(r['local']-r['truth']) for r in daysets),
       guarded_worse=sum(abs(r['guarded']-r['truth'])>abs(r['local']-r['truth']) for r in daysets))
    return dict(results=values,summary=bias_pool)


def joined_score(table,labels,cross):
    records=[];missing=0
    for row in table:
        views=row['cameras']
        keys=[(c,row['day'],t) for c,t in zip(views,row['minutes'])]
        if not all(k in labels for k in keys):
            missing+=1
            continue
        occupied=set()
        empty=set()
        total=0
        for key in keys:
            for place,on in labels[key].items():
                (occupied if on else empty).add(place)
                total+=on
        point=dict(day=row['day'],cameras=tuple(views),span=row['span'],truth=len(occupied),
                  disagreed=len(occupied&empty),truth_duplicates=total-len(occupied),
                  raw=row['raw'],local=row['local'])
        for m in ('weak','guarded'):
            point[m]=row[m]['count']
            freq=Counter()
            for (a,i),(b,j) in row[m]['edges']:
                freq[kind(cross[a].get(i),cross[b].get(j))]+=1
            point[m+'_edges']=freq
        records.append(point)
    info=dict(proposed=len(table),missing=missing,scored=len(records),
          camera_triples=len({r['cameras'] for r in records}),span_minutes=dict(Counter(r['span'] for r in records)))
    info['all']=evaluate(records)
    info['exact_minute']=evaluate([r for r in records if r['span']==0])
    info['no_disagreement']=evaluate([r for r in records if not r['disagreed']])
    info['per_day']=[evaluate([r for r in records if r['day']==d]) for d in sorted({r['day'] for r in records})]
    info['macro_triples']={}
    for m in METHODS:
        values=defaultdict(list)
        for row in records:values[row['cameras']].append(abs(row['truth']-row[m]))
        avg=[np.mean(v) for v in values.values()]
        info['macro_triples'][m]=dict(mae=np.mean(avg),median=np.median(avg),p95=np.quantile(avg,.95))
    return info


def at_locations(data, labels, cross, patches):
    per_view={}
    aggregate=Counter()
    for c in VIEWS:
        counts=Counter()
        for row in data['cameras'][str(c)]['frames']:
            if row['day'] not in data['test_days']:continue
            ref=labels.get((c,row['day'],row['minute']))
            if ref is None:
                counts['frames_missing']+=1
                continue
            active={i for i,_ in row['hits']}
            located={cross[c][i] for i in active if i in cross[c]}
            known=set(cross[c].values())
            occupied={k for k,v in ref.items() if v}
            counts.update(frames=1,visible_slots=len(patches[c]),occupied=len(occupied),
                on_hits=len(located&occupied),wrong_on=len(located-occupied),
                missing_on=len(occupied-located),no_location_on=len(occupied-known),
                predicted_no_match=len(active)-len(located),matched_on_denominator=len(occupied&known),
                empty_hits=len(known-located-occupied),raw_seen=row['n'],local_seen=len(active))
        per_view[str(c)]=dict(counts)
        aggregate.update(counts)
    return dict(totals=dict(aggregate),per_view=per_view)


def score(fetch=False):
    seal=read('parking-seal.json')
    sign=read('parking-groups-seal.json')
    if sign['parent']!=seal['output'] or seal['output']!=sha(OUT/OUTFILE) or sign['seal']!=sha(OUT/GROUPS):
        raise ValueError('Score sealed observations and groups only')
    if fetch:download()
    data=read(OUTFILE); table=read(GROUPS)
    patches,labels=load()
    cross={}; strict={}; summary={}
    for c in VIEWS:
        locations=data['cameras'][str(c)]['centers']
        cross[c],strict[c],summary[str(c)]=match(locations, patches[c])
    by_method={}
    for m in ('weak','replicated','guarded'):
        edges=[x for x in data['links'] if m=='weak' or x[m]]
        by_method[m]={'matched':location_links(edges,cross,patches),
                      'strict':location_links(edges,strict,patches)}
    n=sum(len(v) for v in patches.values())
    assigned=set().union(*(set(r.values()) for r in cross.values()))
    all_slots=set().union(*map(set,patches.values()))
    positions=dict(cameras=summary,global_slots=len(all_slots),assigned_global=len(assigned),
          raw_slots=n,assigned_local=sum(map(len,cross.values())),strict_local=sum(map(len,strict.values())),
          locations=sum(seal['locations']),links=by_method)
    counts=joined_score(table['table'], labels, cross)
    observed=at_locations(data,labels,cross,patches)
    unambiguous=at_locations(data,labels,strict,patches)
    dump('parking.json',dict(anchors=positions,triplets=counts,occupancy=observed,unambiguous=unambiguous,
         release_hashes={n:s[2] for n,s in FILES.items()},inference=sign['seal']))
    print('reference / local / strict / global',n,positions['assigned_local'],positions['strict_local'],
             len(all_slots),len(assigned))
    for m,stats in by_method.items():
        print(m,[(t['same'],t['different'],t['unverified'],t['possible_local_pairs']) for t in stats.values()])
    print('observations',observed['totals'])
    print('evaluation',counts['scored'],counts['missing'])
    for subset in ['all','exact_minute','no_disagreement']:
        print(subset,counts[subset].get('summary'))
        for k,s in counts[subset].get('results',{}).items():
            print(k,s['n'],np.round([s[key] for key in ['mean_reference','mae','bias','exact','under']],4),
                  s.get('active_links'))


if __name__=='__main__':
    score('--download' in sys.argv)
