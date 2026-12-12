"""Post-hoc, order-invariant location support for a fixed three-photo bundle.

Never promote a one-numbering-only link. Applies to archived detector JSONL.
No comparison with annotations or choice by scoring.
"""
import argparse
from dataclasses import replace
from itertools import combinations
from pathlib import Path
import json

from base import OUT, read, sha, dump
from order import ORDER, OPTIONS, edges, PREDICTED
from parking_groups import snapshot
from public_score import accepted
from three import VERSION, DAYS, validate, camera, cameras_pair, assemble, infer, save_local

ROBUST='consensus-local.json'


def consensus(choices):
    if len(choices)!=len(OPTIONS):raise ValueError('Need all six orderings')
    family=[set(edges(links)) for links in choices]
    retained=set.intersection(*family)
    unstable=set.union(*family)-retained
    approved,_,conflicts=accepted(retained)
    if conflicts or set(approved)!=retained:raise ValueError('Unstable closure')
    return sorted(retained),sorted(unstable)


def fit_steady(records):
    data=validate(records)
    ids=sorted({r['cam'] for r in data})
    if len(ids)!=3:raise ValueError('Need exactly three views')
    days=sorted(set.intersection(*[{r['day'] for r in data if r['cam']==c} for c in ids]))[:DAYS]
    m=dict(version=VERSION,method='six_order_agreement',views=ids,days=days)
    if len(days)<DAYS:return dict(m,stamp='insufficient_dates')
    cams={v:camera(data,days,v) for v in ids}
    choices=[]
    for opt in OPTIONS:
        by=dict(zip(ids,opt))
        pairs={(a,b):cameras_pair(replace(cams[a],index=by[a]),replace(cams[b],index=by[b]))
            for a,b in combinations(ids,2)}
        g=assemble(cams,pairs,days)
        choices.append(g['retained'])
    common,other=consensus(choices)
    return dict(m,locations=g['locations'],retained=common,unstable=other,
                alternatives=choices,stamp='candidate_location_only')


def report_limits(active,choices):
    counts=[snapshot(active,edges(c))['count'] for c in choices]
    return [min(counts),max(counts)]


def observe_steady(model,records):
    if model.get('method')!='six_order_agreement':
        raise ValueError('Use steady.py build first')
    records=validate(records)
    if model['stamp']=='candidate_location_only' and sorted(edges(model['retained']))!=consensus(model['alternatives'])[0]:
        raise ValueError('Model no longer consistent')
    result=infer(model,records)
    span=None
    if result['active_locations'] is not None:
        active={(r['camera'],r['anchor']) for r in result['active_locations']}
        span=report_limits(active,model['alternatives'])
    return dict(result,order_sensitivity=span,
                unstable_position_pairs=len(model['unstable']) if 'unstable' in model else None)


def seal():
    m=read('order-seal.json')
    if sha(OUT/ORDER)!=m['output'] or sha(OUT/PREDICTED)!=m['predictions']:
        raise ValueError('Cannot use unsealed source')
    original=read(PREDICTED)
    models={}
    for row in read(ORDER):
        models.setdefault(row['key'],{})[tuple(row['alias'])]=row['edges']
    info={}
    for key,alternatives in models.items():
        if set(alternatives)!=set(OPTIONS):raise ValueError('Missing orders')
        choices=list(alternatives.values())
        links,unstable=consensus(choices)
        for idx in range(len(OPTIONS)):
            assert consensus(choices[idx:]+choices[:idx])==(links,unstable)
        info[key]=dict(retained=links,unstable=unstable)
    counts=[]
    for row in original['table']:
        key='-'.join(map(str,row['cameras']))
        active=set(map(tuple,row['active']))
        span=report_limits(active,list(models[key].values()))
        s=snapshot(active,info[key]['retained'])
        assert s['count']>=span[1]
        counts.append(dict(result=s,order_sensitivity=span))
    dump(ROBUST,dict(models=info,counts=counts))
    dump('consensus-seal.json',dict(source=m['output'],base=m['predictions'],output=sha(OUT/ROBUST),
         code=sha(Path(__file__)),models=len(info),bundles=len(counts)))
    print('sealed',len(info),len(counts))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['build','snapshot','seal'])
    p.add_argument('--observations',type=Path)
    p.add_argument('--model',type=Path)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.mode=='seal':
        seal()
        return
    target=args.model if args.mode=='build' else args.output
    if target is None or args.model is None or args.observations is None:
        p.error('Specify observations and model, plus output for snapshot')
    if target.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        p.error('Use a private output folder outside the repository')
    rows=[json.loads(s) for s in args.observations.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    if args.mode=='build':
        model=fit_steady(rows)
        save_local(target,model)
        print(model['stamp'],len(model['days']))
    else:
        result=observe_steady(json.loads(args.model.read_bytes()),rows)
        save_local(target,result)
        print(result['status'],result['candidate_location_count'],result['order_sensitivity'])


if __name__=='__main__':main()
