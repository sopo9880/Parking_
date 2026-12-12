"""Post-hoc inspection of disagreement without tuning or publishing individual coordinates."""
from collections import Counter
from itertools import combinations
from statistics import median

from base import OUT, dump, read, sha
from decomposition import facts
from three_trial import PREDICTED
from parking_refs import load
from parking_infer import VIEWS


def run():
    if sha(OUT/PREDICTED)!=read('three-seal.json')['sealed']:
        raise ValueError('Predictions were changed')
    data,labels,mapping=facts()
    obs=read(PREDICTED)
    patches,_=load()
    prior={(tuple(x['a']),tuple(x['b'])):x for x in data['links']}
    results=[];overlap=Counter()
    for cameras,model in obs['models'].items():
        views=model['views']
        pval={(tuple(x['a']),tuple(x['b'])):x['adjusted_p'] for x in model['nominees']}
        for a,b in combinations(views,2):
            if set(patches[a])&set(patches[b]):continue
            overlap['view_pairs_with_no_shared_annotated_locations']+=1
            for (c,i),(d,j) in model['retained']:
                if (c,d)==(a,b):
                    overlap['retained']+=1
                    if i in mapping[c] and j in mapping[d]:overlap['known_wrong']+=1
        for (a,i),(b,j) in model['retained']:
            x=mapping[a].get(i)
            y=mapping[b].get(j)
            if x is None or y is None or x==y:continue
            edge=((a,i),(b,j))
            p=prior[edge]
            record=Counter()
            for row in obs['table']:
                if row['cameras']!=views:continue
                keys={c:(c,row['day'],t) for c,t in zip(views,row['minutes'])}
                if not all(k in labels for k in keys.values()):continue
                record['scored']+=1
                act=set(map(tuple,row['active']))
                in_pair=edge[0] in act and edge[1] in act
                if in_pair:
                    record['both_active']+=1
                    record['both_occupied']+=int(labels[keys[a]][x]==1 and labels[keys[b]][y]==1)
                    gt=len({z for k in keys.values() for z,s in labels[k].items() if s})
                    record['numerically_closer_despite_wrong_merge']+=int(row['guarded']['count']>=gt)
            results.append(dict(observations=dict(record),score=p['similarity'],
                        adjusted_p_nine=p['adjusted_p'],adjusted_p_three=pval[edge]))
    confirmed=sum(r['observations'].get('both_active',0) for r in results)
    if confirmed!=read('three.json')['terms']['guarded']['totals']['collapsed_different']:
        raise ValueError('Inspect three-way mis-merges')
    print(results,overlap)
    dump('mismatch.json',dict(incompatible=results,negative_slots=dict(overlap),
         observed_reductions=confirmed))


if __name__=='__main__':
    run()
