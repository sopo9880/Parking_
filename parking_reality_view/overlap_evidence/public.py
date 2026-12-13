"""Score a locked benchmark; all official identifiers in this file are evaluation-only.

Counterfactuals disaggregate improvements in the measurement of occupied locations,
not the identity of individual vehicles. Nothing here writes an inference model.
"""
from collections import Counter, defaultdict
from statistics import mean
import sys

from diagnostics import measures, desc, hist
from frozen import checked, HERE, OLD, PREV, OUT, MANIFEST, read, save, sha
from sets import union_ids, bounds

sys.path.insert(0,str(HERE.parent/'clock_geometry'))
from decomposition import components, facts
from parking_groups import snapshot

WAYS=('separate','learned','oracle_links','oracle_panel','oracle_both','pair_subtraction')


def counterfactuals(occupied,seen,edges):
    """For the three views, use these two explicit intervention axes at scoring only."""
    if set(occupied)!=set(seen) or len(seen)!=3:
        raise ValueError('Expected exactly the same three views')
    truth=set().union(*occupied.values())
    detected=set().union(*seen.values())
    current={(c,i) for c,ids in seen.items() for i in ids}
    oracle={(c,i) for c,ids in occupied.items() for i in ids}
    fixed=snapshot(current,edges)
    known=snapshot(oracle,edges)
    p=union_ids(occupied.values())
    lo,hi=bounds(p.panels,p.inclusive)
    if not lo<=len(truth)<=hi or sum(p)!=len(truth):
        raise ValueError('Infeasible ground truth')
    assert sum(p.panels)-sum(p.inclusive)+p.abc==len(truth)
    multi=Counter(i for c,i in oracle)
    valid_seen={i for c,i in current & oracle}
    misses=oracle-current
    # Same numbered patch must itself be labeled occupied on the peer image.
    supported={(c,i) for c,i in misses if i in valid_seen}
    # A miss may be 'rescued' numerically by a prediction on a patch labeled vacant.
    fp_union_detected=set(detected-truth)
    missed_union=truth-detected
    contradictions=(truth-valid_seen)&detected
    assert len(valid_seen)+len(missed_union)+len(contradictions)==len(truth)
    assert sum(n-1 for n in multi.values())==p.excess
    assert len(supported)<=len(misses)
    terms=Counter()
    unique={}
    # Check both recovered membership sets and the split of duplicate locations.
    for name,nodes,group in [('learned',current,fixed),('oracle_panel',oracle,known)]:
        separate=0
        for comp in components(nodes,group['edges']):
            separate+=len({i for c,i in comp})-1
        ids={i for c,i in nodes}
        split=group['count']-len(ids)+separate
        terms.update({name+'_split':split,name+'_wrong_merge':separate})
        assert split>=0
        unique[name]=int(not (split or separate or ids!=truth))
    unique.update(separate=int(len(current)==len(detected) and detected==truth),
                  oracle_links=int(detected==truth),oracle_both=1)
    counts=dict(separate=len(current),learned=fixed['count'],oracle_links=len(detected),
                oracle_panel=known['count'],oracle_both=len(truth),
                pair_subtraction=len(oracle)-sum(p.inclusive))
    physical=dict(official_view_occupancies=len(oracle),official_union=len(truth),
        correct_view_occurrences=len(current&oracle),missed_view_occurrences=len(misses),
        extra_view_occurrences=len(current-oracle),shared_true_misses=sum(multi[i]>1 for c,i in misses),
        peer_covers_missing_view=len(supported),union_covered_on_true_view=len(valid_seen),
        union_false=len(fp_union_detected),union_missing=len(missed_union),
        union_correct_code_only_on_wrong_view=len(contradictions),
        one_view_occ=sum(v==1 for v in multi.values()),
        two_view_occ=sum(v==2 for v in multi.values()),three_view_occ=p.abc,
        multiple_view_occ=p.shared_objects,excess=p.excess,
        **terms)
    for k in (1,2,3):
        physical['union_missed_all_true_views_'+str(k)]=sum(v==k and i not in valid_seen for i,v in multi.items())
    return dict(terms=physical,counts=counts,exact_locations=unique,
                ambiguous_width=hi-lo,true_triple=p.abc)


def row_score(row,refs,mapper,links):
    views=row['cameras']
    positive={c:{i for i,v in ref.items() if v} for c,ref in zip(views,refs,strict=True)}
    vacant={i for ref in refs for i,v in ref.items() if not v}
    seen={c:set() for c in views}
    for c,i in row['active']:
        if i in mapper[c]:seen[c].add(mapper[c][i])
    edges=[((c,mapper[c][i]),(d,mapper[d][j])) for (c,i),(d,j) in links
           if i in mapper[c] and j in mapper[d]]
    x=counterfactuals(positive,seen,edges)
    truth=set().union(*positive.values())
    x.update(minutes=row['span'],inconsistent_positions=len(truth&vacant))
    identified=sum(any(i in mapper[c] for c,i in group)
                   for group in components(row['active'],row['guarded']['edges']))
    assert x['counts']['learned']==identified
    assert x['counts']['separate']==sum(i in mapper[c] for c,i in row['active'])
    return x


def summarize(records):
    if not records:return None
    y=[r['terms']['official_union'] for r in records]
    totals=Counter()
    for r in records:totals.update(r['terms'])
    trials={}
    for name in WAYS:
        pred=[r['counts'][name] for r in records]
        t=measures(pred,y)
        if name!='pair_subtraction':
            t['locations_and_multiplicity_correct']=sum(r['exact_locations'][name] for r in records)
            t['wrong_location_or_grouping_at_exact']=t['exact']-t['locations_and_multiplicity_correct']
            assert t['wrong_location_or_grouping_at_exact']>=0
        trials[name]=t
    sensitivity={}
    for name in ('oracle_links','oracle_panel'):
        pairs=[abs(r['counts'][name]-r['counts']['oracle_both'])-
               abs(r['counts']['learned']-r['counts']['oracle_both']) for r in records]
        sensitivity[name]=dict(lower=sum(d<0 for d in pairs),same=pairs.count(0),
                               worse=sum(d>0 for d in pairs),mean_abs_delta=mean(pairs))
    return dict(n=len(records),terms=dict(totals),scenarios=trials,vs_learned=sensitivity,
              overlapping_labels_disagree=sum(r['inconsistent_positions']>0 for r in records),
              three_way_sharing=sum(r['true_triple']>0 for r in records),
              ambiguous_given_overlaps=sum(r['ambiguous_width']>0 for r in records),
              interval_width=hist(r['ambiguous_width'] for r in records),
              triple_counts=desc(r['true_triple'] for r in records))


def run():
    checked()
    sealed=read(OUT/MANIFEST)['public']
    source=read(OLD/'three-local.json')
    prior=read(PREV/'three.json')
    if prior['seal']!=sealed:raise ValueError('Source altered')
    _,labels,mapper=facts()
    if not all(len(set(p.values()))==len(p) for p in mapper.values()):
        raise ValueError('Many locations assigned to one official position')
    stats=defaultdict(list)
    missing=0
    for row in source['table']:
        keys=[(c,row['day'],t) for c,t in zip(row['cameras'],row['minutes'],strict=True)]
        if any(k not in labels for k in keys):
            missing+=1
            continue
        m=source['models']['-'.join(map(str,row['cameras']))]
        res=row_score(row,[labels[k] for k in keys],mapper,m['retained'])
        stats['all'].append(res)
        if res['minutes']==0:stats['same_minute'].append(res)
        if not res['inconsistent_positions']:stats['consistent_labels'].append(res)
        if res['minutes']==0 and not res['inconsistent_positions']:stats['same_minute_consistent'].append(res)
    scored={k:summarize(v) for k,v in stats.items()}
    for this,then in [('separate','local'),('learned','guarded')]:
        ref=prior['terms'][then]['matched_domain_diagnostic']
        score=scored['all']['scenarios'][this]
        for k in ('n','mae','rmse'):
            assert abs(score[k]-ref[k])<1e-10
    for k,v in [('learned_split','remaining_duplicates'),('learned_wrong_merge','collapsed_different'),
               ('union_missing','missed_occupied'),('union_false','seen_on_free')]:
        assert scored['all']['terms'][k]==prior['terms']['guarded']['totals'][v]
    save(OUT/'public.json',dict(locked=sealed,program=sha(HERE/'public.py'),
         scored=scored,missing=missing,inputs=len(source['table']),evaluation_only=True))
    for k,p in scored.items():
        print(k,p['n'],p['three_way_sharing'],p['ambiguous_given_overlaps'],
              {key:round(z['mae'],4) for key,z in p['scenarios'].items()})
    print(scored['all']['terms'])


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    run()
