"""Post-hoc audit of evidence sources. No changes to a proposal are written back."""
from collections import Counter, defaultdict
from functools import lru_cache
from time import perf_counter

from record import LAB, write, read, program
from predict import load_locked, lookup, DIRECTIONS, GRAPHS
from witness import compare_local, decide, nodes, active_groups, POLICIES


def summarize(used,possible):
    return dict(N=possible,hits=used,rate=used/possible if possible else None)


def inclusive(table,stored,photos,graphs,freq,keys_by_camera,initial,back,temporal):
    totals=Counter()
    distinct=defaultdict(set)
    repeated=Counter()
    periods=Counter()
    shift=defaultdict(Counter)
    evidence_for_position=Counter()
    for row,obs in zip(table,stored,strict=True):
        views=tuple(row['cameras'])
        graph=graphs[views]
        keys=lookup(row)
        time={c:k[2] for c,k in keys.items()}
        direct={c:photos[k] for c,k in keys.items()}
        base=nodes(direct,'direct')
        supp=nodes(direct,'more')
        assert all(k[1] not in initial for k in keys.values())
        p={q:set(map(tuple,obs[q])) for q in POLICIES}
        actual=decide(direct,graph,time,freq)
        assert actual==p
        before=active_groups(base,graph)['count']
        after=active_groups(base|p['D'],graph)['count']
        totals.update(n=1,groups_added=after-before,changed_bundles=int(before!=after),
            changed_choices=int(p['D']!=p['E']),has_any_D=int(bool(p['D'])),
            without_original=len(p['D']-p['C']),overlap=len(p['D']&p['E']),
            only_d=len(p['D']-p['E']),only_e=len(p['E']-p['D']))
        assert after>=before
        for cam in views:
            here={q:{i for c,i in p[q] if c==cam} for q in p}
            other=[c for c in views if c!=cam]
            base_here=here['B']
            alt_id=dict(direct[cam]['more'])
            asserted=here['D']
            assert len(asserted)==len(here['E'])
            if not base_here:continue
            if asserted:
                totals.update(nonempty_views=1,choice_not_possible=int(len(asserted)==len(base_here)),
                              different_choice_views=int(asserted!=here['E']))
            for q in ('B','C','D','E','Dpast','Dsame'):
                distinct[q].update((keys[cam],alt_id[i]) for i in here[q])
            for i in asserted:
                tag=keys[cam],alt_id[i]
                repeated[tag]+=1
                evidence_for_position[cam,i]+=1
                periods[keys[cam][1]]+=1
            if not temporal:continue
            # Do not use any held-out peer view in this within-clock diagnostic.
            ranked=[(day,[keys_by_camera[c,day,time[c]] for c in other]) for day in initial]
            valid=[(day,lk) for day,lk in ranked if None not in lk]
            assert all(day<row['day'] for day,_ in valid)
            selected=Counter()
            for day,lk in valid:
                candidates=set()
                for k in lk:
                    candidates.update(back(k))
                chosen={i for i in base_here if graph.get((cam,i),set())&candidates}
                selected.update(chosen)
            for i in base_here:
                label='with_today' if i in asserted else 'without_today'
                t=shift[label]
                t.update(n=1,with_control=int(bool(valid)),tests=len(valid),held=selected[i],
                     never=int(bool(valid) and not selected[i]),always=int(bool(valid) and selected[i]==len(valid)))
    return dict(summary=totals,unique={q:len(v) for q,v in distinct.items()},
           once_only_d=len(distinct['D']-distinct['E']),once_only_e=len(distinct['E']-distinct['D']),
           distinct_d_e=len(distinct['D']&distinct['E']),highest_repeat=max(repeated.values(),default=0),
           n_positions=len(evidence_for_position),n_days=len(periods),past_support=shift,
           maximum_from_one_location=max(evidence_for_position.values(),default=0))


def analyze():
    output,inputs,seal=load_locked()
    ref=read(LAB/'results.json')
    assert ref['sealed']==seal['sealed']
    raw,_,positions,freq,graphs,table,test=inputs
    fit=sorted({d for c,d,m in raw['full']}-set(test))
    assert len(fit)==15 and max(fit)<min(test)
    by=defaultdict(list)
    for c,d,m in raw['full']:
        if d in fit:by[c,d].append(m)
    supports={(c,m) for r in table for c,m in zip(r['cameras'],r['minutes'],strict=True)}
    nearest={}
    for d in fit:
        for c,m in supports:
            choices=[q for q in by[c,d] if abs(q-m)<=5]
            nearest[c,d,m]=(c,d,min(choices,key=lambda t:(abs(t-m),t))) if choices else None
    summary={}
    for main,aux in DIRECTIONS:
        summary[main]={}
        photos={tuple(s['key']):s for s in output[main]['photos']}
        @lru_cache(maxsize=None)
        def past_rows(key):
            c=key[0]
            assert key[1] in fit
            z=compare_local(positions[c],raw[main][key],raw[aux][key])
            return {(c,i) for l in ('direct','more') for i,j in z[l]}
        for g in GRAPHS:
            x=inclusive(table,output[main]['decisions'][g],photos,graphs[g],freq,nearest,fit,past_rows,True)
            a=ref['by_input'][main][g]['policies']
            for policy in ('B','C','D','E','Dpast','Dsame'):
                assert x['unique'][policy]==a[policy]['de_repeated']['requested']
            assert x['summary']['only_d']==x['summary']['only_e']
            assert x['summary']['overlap']+x['summary']['only_d']==a['D']['photos']['requested']
            assert x['summary']['without_original']==a['D']['photos']['requested']-a['C']['photos']['requested']
            assert x['past_support']['with_today']['n']==a['D']['photos']['requested']
            summary[main][g]=x
            if g=='standard':
                print(main,x['summary'],x['past_support'],x['once_only_d'],x['once_only_e'])
    write(LAB/'cross-check.json',dict(sealed=seal['sealed'],measures=summary,
            program=program('countercheck.py','CONTROL_ko.md')))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    analyze()
