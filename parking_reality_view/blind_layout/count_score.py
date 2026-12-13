"""Evaluate on official locations after the geometry, date and camera-order controls are sealed."""
from collections import defaultdict,Counter

from storage import ROOT, read, save, sha, code
from count_trial import source,MODES,METHODS,STUDY,edge_set
from temporal_score import unique_stats, category
from field_score import match, load, split, regression


def compare(rows,method,ref='base'):
    raw=[x[method] for x in rows]
    truth=[x['truth'] for x in raw]
    current=[x['total'] for x in raw]
    located=[x['known_count'] for x in raw]
    counts=Counter()
    for x,y in zip(rows,raw):
        before=x[ref]
        a,b=abs(before['total']-y['truth']),abs(y['total']-y['truth'])
        counts['better']+=int(b<a)
        counts['worse']+=int(b>a)
        counts['even']+=int(b==a)
        counts['affected']+=int(before['total']!=y['total'])
        counts['reduction']+=before['total']-y['total']
        for tag in ('correct_collapse','unverified_collapse','collapsed_different'):
            counts[tag]+=y[tag]-before[tag]
        counts['exact_locations']+=y['exact_locations']
        counts['wrong_at_exact']+=y['wrong_at_exact']
    assert counts['reduction']==counts['correct_collapse']+counts['unverified_collapse']+counts['collapsed_different']
    return dict(total=regression(current,truth,False),labeled=regression(located,truth,False),changes=dict(counts))


def site_table(mode, archive, labels, patches):
    table=source(mode if mode!='steady' else 'ordinary')[0]['table']
    maps={c:match(archive['positions'][str(c)],r) for c,r in patches.items()}
    mapper={c:t[0] for c,t in maps.items()}
    unique={c:t[1] for c,t in maps.items()}
    data=[];same_time=[]
    occurrences=defaultdict(list)
    by_day=defaultdict(list)
    coverage=defaultdict(Counter)
    for trial,original in zip(archive['table'],table,strict=True):
        keys=[(c,original['day'],t) for c,t in zip(original['cameras'],original['minutes'],strict=True)]
        if not all(key in labels for key in keys):
            continue
        refs=[labels[key] for key in keys]
        for_camera=dict(zip(original['cameras'],refs,strict=True))
        stats={}
        for m in METHODS:
            r=trial[m]
            stats[m]=split(dict(active=original['active'],local=original['local'],candidate=r),refs,mapper,'candidate')
            extra=edge_set(r['edges'])-edge_set(trial['base']['edges'])
            for link in extra:
                occurrences[m].append(link)
                label=category(link,mapper)
                coverage[m][label]+=1
                if label=='same':
                    occupied=sum(for_camera[c][mapper[c][k]] for c,k in link)
                    coverage[m][('neither_occupied','inconsistent','both_occupied')[occupied]]+=1
        data.append(stats)
        by_day[original['day']].append(stats)
        if len(set(original['minutes']))==1:
            same_time.append(stats)
    distinct={m:set.union(*(edge_set(v[m]) for v in archive['edges'].values())) for m in METHODS}
    values={}
    for m in METHODS:
        added=[e for results in archive['edges'].values() for e in edge_set(results[m])-edge_set(results['base'])]
        extra=distinct[m]-distinct['base']
        daily=[compare(rows,m) for _,rows in sorted(by_day.items())]
        values[m]=dict(positions=unique_stats(list(distinct[m]),mapper),per_triple_additions=unique_stats(added,mapper),
          previously_unlinked=unique_stats(list(extra),mapper),
          strict_new=unique_stats(list(extra),unique),
          active_new=unique_stats(occurrences[m],mapper),agreement=dict(coverage[m]),
          all=compare(data,m),same_minute=compare(same_time,m) if same_time else None,
          day_effects=[dict(n=d['total']['n'],mae=d['total']['mae'],absolute_sum=d['total']['absolute_sum'],
                  better=d['changes']['better'],worse=d['changes']['worse'],
                  affected=d['changes']['affected']) for d in daily])
    return values


def run():
    locks={k:read(ROOT/(k+'-seal.json')) for k in MODES}
    for k,s in locks.items():
        assert s['program']==code(*STUDY) and s['sealed']==sha(ROOT/(k+'-private.json'))
        assert s['source']==source(k)[1]
    patches,labels=load()
    results={}
    for k in MODES:
        r=site_table(k,read(ROOT/(k+'-private.json')),labels,patches)
        results[k]=r
        for name,z in r.items():
            a=z['all']
            u=a['changes']
            print(k,name,round(a['total']['mae'],4),round(a['labeled']['mae'],4),
                  [u[v] for v in ['correct_collapse','collapsed_different','unverified_collapse','better','worse']],
                  z['previously_unlinked']['same'],z['positions']['different'],flush=True)
    save(ROOT/'counts.json',dict(locked={k:v['sealed'] for k,v in locks.items()},
                         scores=results,program=code('count_score.py')))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run()
