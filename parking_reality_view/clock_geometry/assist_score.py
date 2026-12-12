"""Read annotations only after the supplementary observations have been sealed."""
from collections import Counter, defaultdict
from time import perf_counter
import numpy as np

from base import read, dump, sha, OUT
from assist import LOCATIONS
from parking_infer import FEATURES, OUTFILE
from parking_refs import load, match
from parking_score import metrics


def evaluate_location(totals, on, local, other, reasons, center):
    totals['positions']+=1
    totals['occupied' if on else 'free']+=1
    for name,active in [('direct',local),('other',other),('union',local or other)]:
        if active:totals[name+('_tp' if on else '_fp')]+=1
    if other and not local:
        cat='occupied' if on else 'free'
        totals['extra_'+cat]+=1
        totals[cat+'_source_'+reasons]+=1
        totals[cat+('_with_center' if center else '_without_center')]+=1


def ratio(x,n):
    return x/n if n else None


def summary(totals,samples):
    a=totals
    ret=dict(counts=dict(totals))
    for k in ['direct','other','union']:
        hit,false=a[k+'_tp'],a[k+'_fp']
        ret[k]=dict(positive_coverage=ratio(hit,a['occupied']),
            precision=ratio(hit,hit+false),false_on_empty=ratio(false,a['free']))
    ret['extra_precision']=ratio(a['extra_occupied'],a['extra_occupied']+a['extra_free'])
    ret['recovered']=ratio(a['extra_occupied'],a['occupied']-a['direct_tp'])
    if samples:
        x,y,z=np.array(samples).T
        ret['target_count']={'direct':metrics(y,x),'union':metrics(z,x)}
    return ret


def main():
    t=perf_counter()
    stamp=read('assist-seal.json')
    if sha(OUT/LOCATIONS)!=stamp['output'] or read('three-seal.json')['sealed']!=stamp['source']:
        raise ValueError('Supplement not sealed')
    if sha(OUT/OUTFILE)!=read('parking-seal.json')['output'] or sha(OUT/FEATURES)!=read('three-seal.json')['source']:
        raise ValueError('Observations changed')
    dataset=read(OUTFILE)
    rows=read(LOCATIONS)
    patches,labels=load()
    mapper={c:match(dataset['cameras'][str(c)]['centers'],patches[c])[0] for c in patches}
    centers={}
    for r in read(FEATURES):
        if r['day'] not in dataset['test_days']:continue
        c=r['cam']
        b=np.asarray(r['boxes']).reshape(-1,6)
        pts=(b[:,:2]+b[:,2:4])/2
        p=np.array(list(patches[c].values()))
        hit=((pts[None,:,:]>=p[:,None,:2])&(pts[None,:,:]<=(p[:,:2]+p[:,2:])[:,None,:])).all(2).any(1)
        centers[c,r['day'],r['minute']]={k for k,h in zip(patches[c],hit) if h}
    stats=defaultdict(Counter)
    series=defaultdict(list)
    extras=Counter()
    distinct=defaultdict(set)
    events=defaultdict(set)
    by_gap=defaultdict(Counter)
    for row in rows:
        keys={c:(c,row['day'],m) for c,m in zip(row['cameras'],row['minutes'])}
        if any(k not in labels for k in keys.values()):
            extras['sets_skipped']+=1
            continue
        c=row['target']
        goal=keys[c]
        on=labels[goal]
        lookup=mapper[c]
        active=set(row['direct'])
        remote=dict(row['remote'])
        known={lookup[i] for i in active if i in lookup}
        added={lookup[i]:signals for i,signals in remote.items() if i in lookup}
        new=set(remote)-active
        extras.update(targets=1,extra=len(new),unmatched=sum(i not in lookup for i in new))
        split=['all','day'+str(1+dataset['test_days'].index(row['day']))]
        if len(set(row['minutes']))==1:split.append('same_minute')
        truth=sum(on.values())
        for scope in split:
            series[scope].append((truth,len(known),len(known|set(added))))
        for k,y in on.items():
            scopes=split.copy()
            peers=[labels[j][k] for cam,j in keys.items() if cam!=c and k in labels[j]]
            if peers:
                scopes.append('shared')
                scopes.append('disagreed' if any(y!=x for x in peers) else 'shared_unanimous')
            else:scopes.append('no_shared_reference')
            signals=added.get(k,[])
            reason=None
            if signals and k not in known:
                codes={mapper[cam].get(n) for cam,n in signals}
                if k in codes:reason='same'
                elif codes-{None}:reason='different'
                else:reason='unknown'
                cls='occupied' if y else 'free'
                distinct[cls+'_'+reason].add((goal,k))
                events[cls].add((goal,k))
                # Post-score diagnostic. Minimum lag of any directly supporting frame.
                gap=min(abs(keys[cam][-1]-goal[-1]) for cam,n in signals)
                by_gap[gap][cls]+=1
                by_gap[gap][cls+'_'+reason]+=1
                if reason=='same':
                    peer=[labels[keys[cam]][k] for cam,n in signals if mapper[cam].get(n)==k]
                    by_gap[gap][cls+('_source_occupied' if any(peer) else '_source_empty')]+=1
            for s in scopes:
                evaluate_location(stats[s],y,k in known,k in added,reason,k in centers[goal])
    records={k:summary(v,series[k]) for k,v in stats.items()}
    g=stats['all']
    assert g['extra_occupied']+g['extra_free']+extras['unmatched']==extras['extra']
    assert extras['targets']==3*read('three.json')['counts']['scored']
    assert sum(x['counts']['positions'] for s,x in records.items() if s.startswith('day'))==g['positions']
    assert g['direct_tp']+g['extra_occupied']==g['union_tp']
    assert sum(by_gap[g]['free'] for g in by_gap)==g['extra_free']
    out=dict(seal=stamp['output'],added=dict(extras),scores=records,
        source_gap_minutes={str(g):dict(v) for g,v in sorted(by_gap.items())},
        distinct_additions={cls:len(v) for cls,v in events.items()},
        distinct_target_photo_slots={k:len(a) for k,a in distinct.items()},seconds=perf_counter()-t)
    dump('assist.json',out)
    print(dict(extras),out['distinct_target_photo_slots'])
    print(dict(g))
    for k in ('all','shared','shared_unanimous','same_minute'):
        if k in records:
            x=records[k]
            print(k,x['direct']['positive_coverage'],x['union']['positive_coverage'],x['extra_precision'],x['recovered'])


if __name__=='__main__':main()
