"""After prediction, compare held-out anchors and new hypotheses with evaluation-only reference codes."""
from collections import Counter,defaultdict
from itertools import combinations,product

from field_score import match,load,kind,OUT
from storage import ROOT, code, read, sha, save
from temporal_fit import OPTIONS, PROG, FILE, checked
from measure import percentiles


def category(link,mapper):
    (x,i),(y,j)=link
    return kind(mapper[x].get(i),mapper[y].get(j))


def key(link):
    return tuple(sorted(tuple(p) for p in link))


def unique_stats(items,mapper):
    unique=set(map(key,items))
    result=Counter(category(e,mapper) for e in unique)
    return dict(repeated=len(items),distinct=len(unique),same=result['same'],
           different=result['different'],unverified=result['unverified'])


def inspect_geometry(archive,trials,mapper):
    retained={key(link) for g in archive['models'].values() for link in g['retained']}
    all_models={}
    for mode,records in trials['models'].items():
        test=[]
        covered=[]
        for cams,obj in records.items():
            if obj['reason']!='proposed':
                continue
            x,y=map(int,cams.split('-'))
            for i,j in obj['pairs']:
                t=key([[x,i],[y,j]])
                test.append(t)
                if t in retained:
                    covered.append(t)
        all_models[mode]=dict(layout=unique_stats(test,mapper),temporal_witness=unique_stats(covered,mapper))
    return all_models


def evaluate(records,option,mapper):
    held=defaultdict(Counter)
    population=[]
    eligible=[]
    trial_counts=Counter()
    links=defaultdict(list)
    checked_sets=set()
    held_sets=defaultdict(list)
    residuals=defaultdict(list)
    for triple,obs in records.items():
        result=obs[option]
        eligible.extend(result['eligible'])
        trial_counts['pre_conflicts']+=result['conflicts']
        trial_counts['post_conflicts']+=result['blocked']
        links['consistent_no_quality_gate'].extend(result['potential'])
        for k,stats in result['checks'].items():
            checked_sets.add(k)
            a,b=map(int,k.split('-'))
            trial_counts['fitted_combinations']+=1
            trial_counts['qualified_combinations']+=int(stats['eligible'])
            links['all'].extend([[[a,i],[b,j]] for i,j in stats['proposed']])
            for r in stats['holdouts']:
                i,j=r['pair']
                edge=((a,i),(b,j))
                population.append(edge)
                label=category(edge,mapper)
                held_sets[edge].append(r)
                for name in ('all',label):
                    held[name]['total']+=1
                    if r['inside']:
                        held[name]['inside']+=1
                        held[name]['reciprocal_nearest']+=int(r['first'])
                        held[name]['strict']+=int(r['strict'])
                        if r['err'] is not None:
                            residuals[name].append(r['err'])
    all_inside=[t for t,w in held_sets.items() if any(r['inside'] for r in w)]
    always=[t for t in all_inside if all(r['strict'] for r in held_sets[t] if r['inside'])]
    links['qualified']=eligible
    return dict(trials=dict(trial_counts),physical_camera_pairs=len(checked_sets),
        withheld={k:dict(**w,max_error_px=percentiles(residuals[k])) for k,w in held.items()},
        held_out_distinct=unique_stats(population,mapper),ever_inside=unique_stats(all_inside,mapper),
        all_inside_strict=unique_stats(always,mapper),
        proposals={k:unique_stats(v,mapper) for k,v in links.items()})


def run():
    lock=read(ROOT/'temporal-seal.json')
    assert lock['sealed']==sha(FILE) and lock['code']==code(*PROG)
    assert sha(OUT)==read(ROOT/'real-seal.json')['sealed']
    data,sealed=checked('trios')
    assert lock['parent']==sealed
    archive,_=checked('parking')
    boxes,_=load()
    mapper={i:match(archive['cameras'][str(i)]['centers'],boxes[i])[0] for i in boxes}
    records=read(FILE)
    assert records.keys()==data['models'].keys()
    wrong=inspect_geometry(data,read(OUT),mapper)
    result={opt:evaluate(records,opt,mapper) for opt in OPTIONS}
    for m,v in result.items():
        print(m,v['trials'],v['withheld']['all'],v['proposals'])
    print('Union of all learned date anchors and geometry',wrong)
    save(ROOT/'temporal-result.json',dict(controls=wrong,tests=result,
          program=code('temporal_score.py'),locked=lock['sealed']))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run()
