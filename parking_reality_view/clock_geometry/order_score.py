"""Post-score all six channel orderings. No choice of a preferred random stream."""
from collections import defaultdict, Counter
import numpy as np

from base import OUT, dump, read, sha
from order import ORDER, OPTIONS, edges, PREDICTED
from decomposition import facts
from parking_score import kind, metrics


def audit(baseline,by,mapper,include_baseline):
    models=baseline['models']
    records=baseline['table']
    freq=Counter();number=Counter();amb=Counter();pair_kind=Counter()
    changed=set();tested=set()
    for key,variations in by.items():
        if len(variations)!=6:raise ValueError('Missing input order')
        refs=variations[0]['indices']
        assert all(r['indices']==refs for r in variations)
        choices=[set(edges(r['edges'])) for r in variations]
        outcomes=[r['counts'] for r in variations]
        if include_baseline:
            choices.append(set(edges(models[key]['retained'])))
            outcomes.append([records[i]['guarded']['count'] for i in refs])
        linked=set.union(*choices)
        fixed=set.intersection(*choices)
        item=linked-fixed
        freq.update(triples=1,with_edges=len(linked)>0,changed_edges=bool(item),
                    edge_union=len(linked),always=len(fixed),variable=len(item))
        changed.update(item)
        tested.update(linked)
        for (c,i),(d,j) in item:
            amb[kind(mapper[c].get(i),mapper[d].get(j))]+=1
        spread=np.ptp(np.asarray(outcomes,int),axis=0)
        number.update(spread.tolist())
        freq.update(changed_bundles=bool(spread.any()))
    for (c,i),(d,j) in changed:
        pair_kind[kind(mapper[c].get(i),mapper[d].get(j))]+=1
    return dict(combinations=dict(freq),count_span=dict(number),different_sets=sum(n for k,n in number.items() if k),
          unique_pairs=len(tested),variable_pairs=len(changed),
          variable_pairs_by_annotation=dict(pair_kind),repeated_by_annotation=dict(amb))


def run():
    m=read('order-seal.json')
    if sha(OUT/PREDICTED)!=m['predictions'] or sha(OUT/ORDER)!=m['output']:
        raise ValueError('Unsealed')
    base=read(PREDICTED)
    _,labels,lookup=facts()
    refs={}
    for i,r in enumerate(base['table']):
        ids=[(c,r['day'],t) for c,t in zip(r['cameras'],r['minutes'])]
        if all(k in labels for k in ids):
            refs[i]=len({p for k in ids for p,s in labels[k].items() if s})
    by=defaultdict(list)
    variants=defaultdict(list)
    for v in read(ORDER):
        by[v['key']].append(v)
        variants[tuple(v['alias'])].append(v)
    rows={}
    for variant in OPTIONS:
        pred={};allpairs=set()
        times=Counter()
        for r in variants[variant]:
            times.update(removed=r['removed'],added=r['added'],affected=bool(r['added'] or r['removed']))
            allpairs.update(edges(r['edges']))
            for i,k in zip(r['indices'],r['counts'],strict=True):
                assert i not in pred
                pred[i]=k
        assert len(pred)==len(base['table'])
        changes=sum(pred[i]!=base['table'][i]['guarded']['count'] for i in pred)
        gt=Counter(kind(lookup[c].get(i),lookup[d].get(j)) for (c,i),(d,j) in allpairs)
        rows['-'.join(map(str,variant))]=dict(result=metrics([pred[i] for i in refs],list(refs.values())),
            unique_links=len(allpairs),classification=dict(gt),different_from_original=changes,
            schedule_only=dict(times))
    out=dict(six=audit(base,by,lookup,False),including_original=audit(base,by,lookup,True),
         all_orders=rows,stamp=m['output'])
    dump('order.json',out)
    print(out['six'],out['including_original'])
    for k,v in rows.items():print(k,v['classification'],round(v['result']['mae'],4),v['schedule_only'])


if __name__=='__main__':run()
