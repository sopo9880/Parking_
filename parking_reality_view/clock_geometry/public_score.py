"""Count the union actually visible to each camera triplet after all links have been sealed."""
from collections import Counter,defaultdict
from itertools import combinations
from math import sqrt
from time import perf_counter
import numpy as np

from base import OUT,read,sha,dump
from observations import scenes,ids_for_evaluation

METHODS='ABCDE'


def accepted(edges):
    """Require one observation per view and a complete graph for three-way links."""
    if not edges:return [],0,0
    graph=defaultdict(set)
    for a,b in edges:
        graph[a].add(b);graph[b].add(a)
    visited=set();savings=0;conflicting=0;kept=[]
    for node in graph:
        if node in visited:continue
        stack=[node];component=set()
        while stack:
            here=stack.pop()
            if here in component:continue
            component.add(here)
            stack.extend(graph[here]-component)
        visited.update(component)
        n=len(component)
        if n!=len({x[0] for x in component}) or any(len(graph[x])!=n-1 for x in component):
            conflicting+=1
            continue
        kept.extend(combinations(sorted(component),2))
        savings+=n-1
    return kept,savings,conflicting


def report(x):
    n=x['n']
    def divide(a,b):
        return x[a]/x[b] if x[b] else None
    return dict(observations=dict(x),mae=x['absolute']/n,rmse=sqrt(x['squared']/n),
                signed_mean=x['signed']/n,exact=x['exact']/n,within_one=x['near']/n,
                under=x['under']/n,over=x['over']/n,precision=divide('correct','kept'),
                recall=divide('correct','actual_pairs'),false_merge=divide('wrong','kept'),
                false_exact=divide('wrong_when_exact','exact'),
                false_no_overlap=divide('wrong_without_shared','no_shared'),
                identity_and_exact=x['all_right']/n)


def reduce_triplets(obs,predictions):
    triples=list(combinations(range(len(obs)),3))
    stats={method:Counter() for method in METHODS}
    out={}
    for t in range(len(obs[0])):
        labels={(i,j):int(k) for i,c in enumerate(obs) for j,k in enumerate(c[t])}
        ids=[set(map(int,cam[t])) for cam in obs]
        common={key:len(ids[key[0]]&ids[key[1]]) for key in predictions}
        for tri in triples:
            a,b,c=tri
            directions=[(a,b),(a,c),(b,c)]
            true=len(ids[a]|ids[b]|ids[c])
            total=sum(len(ids[i]) for i in tri)
            dupes=sum(common[d] for d in directions)
            for m in METHODS:
                if m=='A':
                    accepted_links=[];saved=0;conflicts=0
                else:
                    proposed=[]
                    for pair in directions:proposed.extend(predictions[pair][m].get(t,()))
                    accepted_links,saved,conflicts=accepted(proposed)
                wrong=sum(labels[i]!=labels[j] for i,j in accepted_links)
                delta=total-saved-true
                stats[m].update(n=1,absolute=abs(delta),squared=delta**2,signed=delta,
                    exact=int(delta==0),near=int(abs(delta)<=1),under=int(delta<0),over=int(delta>0),
                    kept=len(accepted_links),wrong=wrong,correct=len(accepted_links)-wrong,
                    wrong_when_exact=int(wrong>0 and delta==0),
                    all_right=int(wrong==0 and delta==0 and len(accepted_links)==dupes),
                    conflicts=conflicts,actual_pairs=dupes,no_shared=int(dupes==0),
                    wrong_without_shared=int(wrong>0 and dupes==0),raw_boxes=total,true_union=true)
    return stats


def load_predictions(name,obs,seal):
    key=name+'.json'
    p=OUT/'pairs-private'/key
    if seal['digests'][key]!=sha(p):raise ValueError('Prediction file changed')
    stored=read('pairs-private/'+key)
    if stored['views']!=len(obs):raise ValueError('Different number of cameras')
    linked={}
    pairs={}
    for pair,entry in stored['pairs'].items():
        a,b=map(int,pair.split('-'))
        by_mode={m:defaultdict(list) for m in METHODS[1:]}
        reference=sum(len(set(i)&set(j)) for i,j in zip(obs[a],obs[b]))
        mdata={}
        for method,rows in entry['nominations'].items():
            hits=0
            for t,i,j in rows:
                by_mode[method][t].append(((a,i),(b,j)))
                hits+=int(obs[a][t][i]==obs[b][t][j])
            mdata[method]=dict(links=len(rows),correct=hits)
        linked[(a,b)]=by_mode
        if entry['delay_test']:
            pairs[pair]=dict(shared=reference,methods=mdata,delay=entry['delay_test'],
                         full_fit=entry['train']['H'] is not None,pass_dev=entry['train']['ok'])
    return linked,pairs


def score():
    start=perf_counter()
    seal=read('public-seal.json')
    by_set={};by_scene={};pairs={}
    for name,observations,end,first in scenes():
        lab=ids_for_evaluation(observations[first:])
        edges,primary=load_predictions(name,lab,seal)
        group='pedestrian' if name=='wildtrack' else name.split('-')[1]
        current=reduce_triplets(lab,edges)
        if group not in by_set:by_set[group]={m:Counter() for m in METHODS}
        by_scene[name]={m:report(s) for m,s in current.items()}
        for m,s in current.items():by_set[group][m].update(s)
        pairs[name]=primary
        print('scored',name,current['A']['n'],round(perf_counter()-start,2),flush=True)
    summary={k:{m:report(s) for m,s in v.items()} for k,v in by_set.items()}
    for key,r in summary.items():
        for m,row in r.items():
            print(key,m,'mae %.4f / %.4f exact / %.4f all'%
                       (row['mae'],row['exact'],row['identity_and_exact']),
                       row['observations']['kept'],row['observations']['wrong'])
    dump('triplets.json',dict(sets=summary,scenes=by_scene,elapsed_s=perf_counter()-start))
    dump('primary-public.json',dict(pairs=pairs))


if __name__=='__main__':score()
