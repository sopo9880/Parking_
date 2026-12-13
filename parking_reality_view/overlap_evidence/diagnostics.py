"""Scoring functions on counts. Tables are aggregated, not state-transition models."""
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import mean, median

from sets import bounds, enumerate_profiles, profile_report, min_edit


def desc(values):
    values=list(values)
    if not values:return None
    return dict(min=min(values),median=median(values),mean=mean(values),max=max(values))


def hist(values):
    return {str(k):v for k,v in sorted(Counter(values).items())}


def signs(p,y):
    if p==y:return 'exact'
    if p*y>0:return 'direction_only'
    if p*y<0:return 'opposite'
    return 'unchanged' if not p else 'spurious_change'


def measures(pred,target):
    assert len(pred)==len(target)
    dif=[p-t for p,t in zip(pred,target)]
    return dict(n=len(dif),mae=mean(abs(x) for x in dif),rmse=mean(x*x for x in dif)**.5,
                signed_mean=mean(dif),exact=dif.count(0),within_one=sum(abs(x)<=1 for x in dif),
                over=sum(x>0 for x in dif),under=sum(x<0 for x in dif),
                max_absolute=max(map(abs,dif)))


def increments(values):
    return [y-x for x,y in zip(values,values[1:])]


def change_report(pred,target):
    statuses=defaultdict(Counter)
    for p,y in zip(increments(pred),increments(target),strict=True):
        b=statuses['increase' if y>0 else ('decrease' if y<0 else 'unchanged')]
        b['n']+=1
        b[signs(p,y)]+=1
    return {n:dict(v) for n,v in statuses.items()}


def collisions(keys,targets):
    """In-sample optimistic lower bounds. Never export a mapping for inference."""
    blocks=defaultdict(list)
    for key,goal in zip(keys,targets,strict=True):blocks[key].append(goal)
    count=len(targets)
    ambiguous=[b for b in blocks.values() if len(set(b))>1]
    l1=sum(sum(abs(k-median(v)) for k in v) for v in ambiguous)
    sse=sum(sum((k-mean(v))**2 for k in v) for v in ambiguous)
    errors=sum(len(v)-max(Counter(v).values()) for v in ambiguous)
    return dict(n=count,keys=len(blocks),repeated_keys=sum(len(v)>1 for v in blocks.values()),
        unique_input_rows=sum(len(v)==1 for v in blocks.values()),
        conflicting_keys=len(ambiguous),conflicting_rows=sum(map(len,ambiguous)),
        best_possible_exact=count-errors,min_incorrect=errors,mae_lower=l1/count,
        rmse_continuous_lower=(sse/count)**.5,
        max_spread=max(max(v)-min(v) for v in blocks.values()))


def assessment(margins,target):
    cases=[profile_report(tuple(p),t) for p,t in zip(margins,target,strict=True)]
    good=[q for q in cases if q['feasible']]
    spans=[bounds(x) for x in margins]
    item=dict(n=len(margins),consistent=len(good),
       width=desc(hi-lo for lo,hi in spans),
       below=sum(v<a for (a,b),v in zip(spans,target)),
       above=sum(v>b for (a,b),v in zip(spans,target)),
       min_error_if_free_to_merge=mean(max(a-y,y-b,0) for (a,b),y in zip(spans,target)))
    if not good:return item
    def number(key):return sum(q[key]==1 for q in good)
    def dist(key):return desc(q[key] for q in good)
    def of(ranges):
        return dict(minimum=desc(x[0] for x in ranges),maximum=desc(x[1] for x in ranges),
            fixed=sum(a==b for a,b in ranges),width=desc(b-a for a,b in ranges))
    item.update(full=dist('patterns'),only_one=number('patterns'),
        tree=dist('tree_patterns'),tree_only_one=number('tree_patterns'),
        tree_feasible=sum(x['tree_patterns']>0 for x in good),
        tree_both_pairs_positive=dist('tree_positive'),
        tree_positive_feasible=sum(x['tree_positive']>0 for x in good),
        tree_positive_unique=number('tree_positive'),
        inclusive={k:of([q['pair_ranges'][k] for q in good]) for k in ('ab','ac','bc')},
        triple=of([x['three'] for x in good]),shared_objects=of([x['multi'] for x in good]),
        single_view_objects=of([x['sole'] for x in good]),
        worst_remaining_given_union_and_pairs={s:desc(x['worst_remaining_given_union_and_pairs'][s] for x in good)
            for s in good[0]['worst_remaining_given_union_and_pairs']},
        ambiguity_after_three_exact_pair_counts=dict(
            possible=sum(x['union_width_if_all_pairs_known'][1]>0 for x in good),
            inevitable=sum(x['union_width_if_all_pairs_known'][0]>0 for x in good),
            worst_case_width=desc(x['union_width_if_all_pairs_known'][1] for x in good)))
    return item


@lru_cache(maxsize=1024)
def least_changes(first,second):
    p=enumerate_profiles(first[:3],first[3])
    q=enumerate_profiles(second[:3],second[3])
    if not p or not q:return None
    possible=max(abs(a-b) for a,b in zip(first,second))
    if first==second:return 0
    answer=max(first[3],second[3])
    for r in p:
        for s in q:
            answer=min(answer,min_edit(r,s))
            if answer==possible:return answer
    return answer


def field_transitions(margins,u,occupied,d):
    rows=[]
    sums=list(map(sum,margins))
    dsum=list(map(sum,d))
    loss=[x-y for x,y in zip(sums,u)]
    for i in range(1,len(u)):
        du=u[i]-u[i-1]
        do=occupied[i]-occupied[i-1]
        ds=sums[i]-sums[i-1]
        dd=dsum[i]-dsum[i-1]
        dx=loss[i]-loss[i-1]
        assert ds-du==dx
        counts=tuple(b-a for a,b in zip(margins[i-1],margins[i]))
        new=tuple(b-a for a,b in zip(d[i-1],d[i]))
        mv=least_changes(margins[i-1]+(u[i-1],),margins[i]+(u[i],))
        rows.append(dict(endpoint_s=i*10,ref=du,occ=do,panels=counts,observed=new,field_sum=ds,
                         detected_sum=dd,excess=dx,least_changed=mv,
                         historical_sum_match=signs(ds,du),observed_sum_match=signs(dd,du)))
    def group(rr):
        return dict(n=len(rr),same_vector=sum(not any(x['panels']) for x in rr),
            same_detected_vector=sum(not any(x['observed']) for x in rr),
            same_excess=sum(not x['excess'] for x in rr),
            occupied_changed=sum(x['occ']!=0 for x in rr),
            min_changes=hist(x['least_changed'] for x in rr if x['least_changed'] is not None),
            panels=dict(Counter(x['historical_sum_match'] for x in rr)),
            detected=dict(Counter(x['observed_sum_match'] for x in rr)))
    groups={name:group([x for x in rows if ((x['ref']>0)-(x['ref']<0))==code])
            for name,code in [('increase',1),('decrease',-1),('unchanged',0)]}
    groups['all']=group(rows)
    return rows,groups
