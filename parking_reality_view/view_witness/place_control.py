"""Post-hoc diagnostic conditioned on the automatic location. Does not change any detection."""
from collections import defaultdict, Counter
from functools import lru_cache
import numpy as np
from record import LAB, read, write, digest, program
from witness import compare_local
from predict import GRAPHS, DIRECTIONS, lookup, load_locked


def same_place(data):
    """Expected overlap at one place and exact convolution across independent shifts."""
    dist=np.array([1.0])
    same=np.zeros(92,dtype=int)
    counts=Counter()
    by_pos=[]
    for key,obs in data.items():
        x,y=np.asarray(obs,int).T
        if not len(x):continue
        selected=int(x.sum())
        present=int(x@y)
        n=len(x)
        counts.update(places=1,opportunities=n,added=selected,with_evidence=present,
                      other=n-selected,other_with_evidence=int(y.sum()-present))
        if selected==0:
            counts.update(no_selection=1)
            continue
        counts.update(selected_places=1,always=int(selected==n))
        if selected<n:
            change=present/selected - (int(y.sum())-present)/(n-selected)
            counts.update(mixed_places=1,mixed_selected=selected,mixed_evidence=present,
                          mixed_unselected=n-selected,mixed_other_evidence=int(y.sum())-present,
                          higher=int(change>0),equal=int(change==0),lower=int(change<0))
        values=np.asarray([np.roll(x,r)@y for r in range(n)],int)
        assert values[0]==present and values.sum()==selected*y.sum()
        by_pos.append(selected*int(y.sum())/n)
        dist=np.convolve(dist,np.bincount(values)/n)
        same+=values[np.arange(len(same))%n]
    expected=float(np.arange(len(dist))@dist)
    assert abs(dist.sum()-1)<1e-8 and abs(expected-sum(by_pos))<1e-8
    actual=counts['with_evidence']
    assert same[0]==actual
    interval=[int(np.searchsorted(np.cumsum(dist),p)) for p in (.025,.50,.975)]
    return dict(counts,expected=expected,reference_quantiles=interval,
                independent_mass_at_or_above_observed=float(dist[actual:].sum()),
                shared_0_to_91=dict(minimum=int(same.min()),median=float(np.median(same)),
                    maximum=int(same.max()),at_or_above=int((same>=actual).sum())),
                distribution=dist.tolist())


def site():
    from site_run import PART, STAMP, CODE, SPLIT, inputs
    from anchors import assignment
    lock=read(STAMP)
    assert digest(PART)==lock['sealed'] and program(*CODE)==lock['code']
    payload=read(PART)
    loc=payload['positions']
    eligible={z['tick']:z for z in payload['rows'] if z['tick'] is not None and SPLIT<z['tick']<12300}
    assert len(eligible)==92
    raw={r['t']:r['by_camera_xyxy'] for r in inputs()}
    tests=[defaultdict(list) for _ in range(2)]
    for t,r in sorted(eligible.items()):
        neighbors=[assignment(loc,raw[t+i]) for i in (-8,-6,-4,-2,2,4,6,8)]
        for c in loc:
            active={i for i,j in r['hits'][c]}
            aux={i for i,j in r['local'][c]['more']}
            for i in range(len(loc[c])):
                if i in active:continue
                seen=[any(j==i for j,_ in sample[c]) for sample in neighbors]
                tests[0][c,i].append((i in aux,any(seen[:4]) and any(seen[4:])))
                tests[1][c,i].append((i in aux,all(seen)))
    out=dict(both=same_place(tests[0]),all_eight=same_place(tests[1]))
    prev=read(LAB/'site-check.json')['neighboring']['per_condition']
    for name,field in [('both','both'),('all_eight','eight')]:
        assert out[name]['with_evidence']==prev['additional'][field]
        assert out[name]['other_with_evidence']==prev['absent'][field]
        assert out[name]['added']==prev['additional']['complete']
    return out


def repeated():
    data,(boxes,_,places,_,models,table,test),seal=load_locked()
    train=sorted({k[1] for k in boxes['full']}-set(test))
    times=defaultdict(list)
    for c,d,m in boxes['full']:
        if d in train:times[c,d].append(m)
    @lru_cache(maxsize=None)
    def prior(c,d,m):
        selected=[t for t in times[c,d] if abs(t-m)<=5]
        return (c,d,min(selected,key=lambda t:(abs(t-m),t))) if selected else None
    out={}
    checks=read(LAB/'cross-check.json')
    assert checks['sealed']==seal['sealed']
    for name,other in DIRECTIONS:
        @lru_cache(maxsize=None)
        def active(key):
            c=key[0]
            saved=compare_local(places[c],boxes[name][key],boxes[other][key])
            return {(c,i) for mode in ('direct','more') for i,_ in saved[mode]}
        out[name]={}
        for g in GRAPHS:
            buckets=defaultdict(lambda:[Counter(),Counter()])
            local=[Counter(),Counter()]
            decisions=data[name]['decisions'][g]
            for r,bundle in zip(table,decisions,strict=True):
                cams=tuple(r['cameras'])
                graph=models[g][cams]
                keys=lookup(r)
                selected=set(map(tuple,bundle['D']))
                for c,i in bundle['B']:
                    if (c,i) not in graph:continue
                    held=(c,i) in selected
                    snapshots=[]
                    for day in train:
                        peers=[prior(v,day,keys[v][-1]) for v in cams if v!=c]
                        if None in peers:continue
                        snapshots.append(any(active(k)&graph[c,i] for k in peers))
                    if not snapshots:continue
                    observations=Counter(checks=len(snapshots),yes=sum(snapshots),n=1)
                    buckets[cams,c,i][held].update(observations)
                    local[held].update(observations)
            common=[pair for pair in buckets.values() if all(v['n'] for v in pair)]
            flags=[sum((pair[i] for pair in common),Counter()) for i in range(2)]
            reference=checks['measures'][name][g]['past_support']['with_today']
            assert local[1]['checks']==reference['tests'] and local[1]['yes']==reference['held']
            out[name][g]=dict(groups=len(buckets),distinct_today=len(common),
                all=dict(not_chosen=local[0],chosen=local[1]),
                same_triple_place=dict(not_chosen=flags[0],chosen=flags[1]))
    return out


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    x,y=site(),repeated()
    for k,v in x.items():print(k,{i:e for i,e in v.items() if i!='distribution'})
    for k,v in y.items():print(k,v['standard'])
    write(LAB/'place.json',dict(site=x,other_days=y,program=program('place_control.py','PLACE_ko.md'),
        site_parent=digest(LAB/'panels-private.json'),parent=digest(LAB/'frozen-private.json')))
