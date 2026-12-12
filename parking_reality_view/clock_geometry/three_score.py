"""Audit three-only predictions after locking the model and every picture group."""
from collections import Counter
from itertools import combinations

import numpy as np

from base import OUT, read, dump, sha
from decomposition import ledger
from parking_groups import GROUPS
from parking_infer import VIEWS, OUTFILE
from parking_score import match, location_links, joined_score, load
from three_trial import PREDICTED


def row_key(r):
    return tuple(r['cameras']),r['day'],tuple(r['minutes'])


def compare(rows, controls, labels):
    controls={row_key(r):r for r in controls}
    if len(controls)!=len(rows) or set(controls)!=set(map(row_key,rows)):
        raise ValueError('Sample selection changed')
    close=Counter()
    combined=[]
    per_triple={}
    for r in rows:
        other=controls[row_key(r)]
        if not all(r[k]==other[k] for k in ['active','raw','local','span']):
            raise ValueError('Raw evidence changed')
        combined.append(dict(r,weak=other['weak']))
        keys=[(c,r['day'],t) for c,t in zip(r['cameras'],r['minutes'])]
        if not all(k in labels for k in keys):continue
        true=len({s for k in keys for s,v in labels[k].items() if v})
        a,b=r['guarded']['count'],other['guarded']['count']
        close.update(count_changed=int(a!=b),lower_error=int(abs(a-true)<abs(b-true)),
                     higher_error=int(abs(a-true)>abs(b-true)),
                     improved_vs_local=int(abs(a-true)<abs(r['local']-true)),
                     worse_vs_local=int(abs(a-true)>abs(r['local']-true)))
        k='-'.join(map(str,r['cameras']))
        g=per_triple.setdefault(k,Counter())
        g.update(n=1,reference=true,local_abs=abs(r['local']-true),
                 guarded_abs=abs(a-true),nine_abs=abs(b-true))
    return combined,dict(close),per_triple


def score():
    stamp=read('three-seal.json')
    if sha(OUT/PREDICTED)!=stamp['sealed']:raise ValueError('Unsealed group predictions')
    if sha(OUT/OUTFILE)!=read('parking-seal.json')['output'] or sha(OUT/GROUPS)!=read('parking-groups-seal.json')['seal']:
        raise ValueError('Earlier benchmark changed')
    prior=read(OUTFILE)
    actual=read(PREDICTED)
    boxes,labels=load()
    cross={};strict={}
    for i in VIEWS:
        a=prior['cameras'][str(i)]['centers']
        cross[i],strict[i],_=match(a,boxes[i])
    joined,changes,per_triple=compare(actual['table'],read(GROUPS)['table'],labels)
    records=joined_score(joined,labels,cross)
    decomposition=ledger(joined,labels,cross)
    statistics={}
    for key in ('nominees','retained'):
        occurrence=Counter()
        conflicts=0
        for m in actual['models'].values():
            for c in m['views']:
                if prior['cameras'][str(c)]['centers']!=m['locations'][str(c)]:
                    raise ValueError('Location discovery depended on a different camera')
            conflicts+=m['conflicts']
            for e in m[key]:
                a,b=(e['a'],e['b']) if key=='nominees' else e
                occurrence[tuple(sorted((tuple(a),tuple(b))))]+=1
        single=[dict(a=i,b=j) for i,j in occurrence]
        reps=[dict(a=i,b=j) for i,j in occurrence.elements()]
        assert max(occurrence.values(),default=0)<=7
        statistics[key]=dict(unique=location_links(single,cross,boxes),
                             strict_unique=location_links(single,strict,boxes),
                             frequency=dict(Counter(occurrence.values())),conflict_components=conflicts)
        repeated=location_links(reps,cross,boxes)
        statistics[key]['repeated']={k:repeated[k] for k in ['proposals','same','different','unverified']}
    outcome=dict(better=sum(x['guarded_abs']<x['local_abs'] for x in per_triple.values()),
        same=sum(x['guarded_abs']==x['local_abs'] for x in per_triple.values()),
        worse=sum(x['guarded_abs']>x['local_abs'] for x in per_triple.values()))
    elapsed=stamp['update_ms']
    dump('three.json',dict(links=statistics,counts=records,terms=decomposition,paired=changes,
         per_triple=per_triple,compare_local=outcome,seal=stamp['sealed'],snapshot_ms=elapsed))
    print('links',statistics['retained']['unique'],statistics['retained']['repeated'])
    print('sets',changes,outcome)
    print('all',records['all']['results']['guarded'])
    print('known',decomposition['guarded']['matched_domain_diagnostic'])


if __name__=='__main__':
    score()
