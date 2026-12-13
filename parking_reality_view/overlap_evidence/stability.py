"""Post-hoc sensitivity. Time samples within an operator point are repeated observations."""
from collections import defaultdict
from statistics import mean
import numpy as np
from frozen import OUT, HERE, read, save, sha
from anchors import sealed
from points import references, SCALE, METHODS


def equal_weight(observations):
    seen=defaultdict(list)
    for r in observations:
        if r['value']=='OCCUPIED':seen[r['local']].append(r)
    stats={}
    for name in ('direct','active','sole_direct','sole_active'):
        rates=[mean(int(v[name]) for v in s) for s in seen.values()]
        stats[name]=dict(supported_at_least_once=sum(r>0 for r in rates),
                        supported_every_time=rates.count(1),macro_support=mean(rates))
    return dict(points=len(seen),observations=sum(map(len,seen.values())),
                with_repeats=sum(len(v)>1 for v in seen.values()),by_support=stats)


def count_changes(obs):
    """Switches of selected automatic location indices, not changes of vehicle identity."""
    active=set()
    for x in obs:active.update(x)
    return dict(any=sum(bool(x) for x in obs),different_indices=len(active),
        concurrent=sum(len(x)>1 for x in obs),
        changes_without_blank=sum(bool(p and q and not(p&q)) for p,q in zip(obs,obs[1:])),
        present_toggles=sum(bool(p)!=bool(q) for p,q in zip(obs,obs[1:])))


def run():
    saved=sealed()
    refs=references()
    records=read(OUT/'review-private.json')
    by={}
    for mode in METHODS:
        prior=records[mode]
        by[mode]=dict(all=equal_weight(prior),online=equal_weight([r for r in prior if r['online']]))
    grouped=defaultdict(list)
    for k,p in refs.items():
        q=np.asarray(saved['anchors'][k])*SCALE
        bottom=np.stack(((q[:,0]+q[:,2])/2,q[:,3]),axis=1)
        for point in p['points'].values():
            ids=set(np.where(np.linalg.norm(bottom-np.asarray(point),axis=1)<=20)[0])
            shots=[ids&{i for i,j in step['hits'][k]} for step in saved['records'] if step['held']]
            data=count_changes(shots)
            grouped['none' if not ids else 'one' if len(ids)==1 else 'multiple'].append(data)
    table={}
    for key,r in grouped.items():
        table[key]=dict(points=len(r),ever_seen=sum(a['any']>0 for a in r),
           multiple_indices_used=sum(a['different_indices']>1 for a in r),
           any_concurrent=sum(a['concurrent']>0 for a in r),
           with_switch=sum(a['changes_without_blank']>0 for a in r),
           totals={s:sum(a[s] for a in r) for s in ('any','concurrent','changes_without_blank','present_toggles')})
    # A single image detection may be close to multiple points. These are unassigned neighborhoods.
    save(OUT/'stability.json',dict(program=sha(HERE/'stability.py'),evaluation=sha(OUT/'points.json'),
              by_method=by,neighborhoods_not_unique=table))
    print(by['bottom20']['online'])
    print(table)


if __name__=='__main__':run()
