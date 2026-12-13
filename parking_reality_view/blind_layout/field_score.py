"""Evaluation-only archive lookup. No site map, site judgments, IDs or site frames."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys

from storage import ROOT, SRC, read, save, code, sha
from field_fit import OUT, FITCODE, checked
from measure import regression
sys.path.append(str(SRC.parent/'clock_geometry'))
from parking_refs import load, match
from decomposition import split
from parking_score import kind


def reasons(views):
    return dict(observations=sum(d['tests'] for d in views.values()),pairs=len(views),
                proposals=sum(x['reason']=='proposed' for x in views.values()),
                reasons=dict(Counter(v['reason'] for v in views.values())))


def links(views,mapper):
    truth=Counter()
    for key,model in views.items():
        a,b=map(int,key.split('-'))
        for i,j in model.get('pairs',[]):
            truth[kind(mapper[a].get(i),mapper[b].get(j))]+=1
    return dict(proposed=sum(truth.values()),matched=truth['same'],different=truth['different'],
                unverified=truth['unverified'])


def assess(triples,est,labels,mapping):
    terms=Counter()
    counts=[];truth=[];known=[]
    for test,row in zip(est,triples['table'],strict=True):
        keys=[(c,row['day'],t) for c,t in zip(row['cameras'],row['minutes'],strict=True)]
        if not all(k in labels for k in keys):
            terms['no_label']+=1
            continue
        refs=[labels[k] for k in keys]
        r = split(dict(active=row['active'],local=len(row['active']),candidate=test),refs,mapping,'candidate')
        terms.update(r)
        terms['groups_blocked']+=test.get('abstained',0)
        counts.append(r['total'])
        truth.append(r['truth'])
        known.append(r['known_count'])
    return dict(all_anchors=regression(counts,truth,False),labeled_only=regression(known,truth,False),
                terms=dict(terms))


def run():
    stamp=read(ROOT/'real-seal.json')
    assert stamp['sources']==code(*FITCODE) and stamp['sealed']==sha(OUT)
    estimates=read(OUT)
    public,first=checked('parking')
    triples,second=checked('trios')
    assert first==stamp['parents']['parking'] and second==stamp['parents']['trios']
    boxes,labels=load()
    matchers={c:match(public['cameras'][str(c)]['centers'],p) for c,p in boxes.items()}
    mapper={c:z[0] for c,z in matchers.items()}
    unique={c:z[1] for c,z in matchers.items()}
    common=[len(set(mapper[a].values())&set(mapper[b].values())) for a,b in combinations(sorted(boxes),2)]
    info=dict(target_locations=sum(map(len,boxes.values())),matched=sum(map(len,mapper.values())),
        overlapping=sum(common),eight_or_more=sum(n>=8 for n in common),disjoint=sum(n==0 for n in common))
    sites={}
    for name,z in estimates['field'].items():
        sites[name]={m:dict(**reasons(rows),
             pairs_summary=[dict(sizes=v['sizes'],status=v['reason'],candidates=v['qualified'],tests=v['tests'])
                           for v in rows.values()]) for m,rows in z.items()}
    combined={}
    nojoin=[dict(edges=[],count=r['local']) for r in triples['table']]
    baseline=[r['guarded'] for r in triples['table']]
    for m,views in estimates['models'].items():
        combined[m]=dict(**reasons(views),position_pairs=links(views,mapper),unique=links(views,unique))
    tests={**estimates['predictions'],'separate':nojoin,'temporal':baseline}
    evaluations={k:assess(triples,v,labels,mapper) for k,v in tests.items()}
    result=dict(site_observations=sites,scope_unique=None,physical_space=None,
               public_map=info,layout=combined,counts=evaluations,program=code('field_score.py'),
               source=stamp['sealed'])
    save(ROOT/'real-result.json',result)
    print('Position references', info)
    print('Proposals',combined)
    for key,rec in evaluations.items():
        print(key,rec['all_anchors']['n'],rec['all_anchors']['mae'],rec['terms']['collapsed_different'],
              rec['terms']['correct_collapse'],rec['terms']['unverified_collapse'])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run()
