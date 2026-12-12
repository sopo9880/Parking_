"""Combine three views only when their pair graph is internally consistent. No scoring."""
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path
from time import perf_counter
from base import OUT, dump, read, sha
from parking_infer import OUTFILE, VIEWS
from public_score import accepted

GROUPS='parking-groups-local.json'


def align_times(first, second, third):
    """Use closest times first. Each list is one day's observations in minutes."""
    proposals=[]
    for a in first:
        b=[t for t in second if abs(a-t)<=5]
        c=[t for t in third if abs(a-t)<=5]
        for ts in product([a],b,c):
            span=max(ts)-min(ts)
            if span<=5:
                proposals.append((span,min(ts),ts))
    used=[set(),set(),set()]
    for _,_,times in sorted(proposals):
        if any(t in seen for t,seen in zip(times,used)):continue
        for t,seen in zip(times,used):seen.add(t)
        yield times


def keep(links, cameras, strong):
    graph=[(tuple(e['a']), tuple(e['b'])) for e in links
           if (not strong or e['guarded']) and e['a'][0] in cameras and e['b'][0] in cameras]
    return accepted(graph)


def snapshot(active, connections):
    edges=[(i,j) for i,j in connections if i in active and j in active]
    kept, drop, conflicts = accepted(edges)
    if len(kept)!=len(edges) or conflicts:
        raise ValueError('An accepted component must be complete')
    return dict(count=len(active)-drop, reductions=drop, edges=kept)


def run():
    started=perf_counter()
    stamp=read('parking-seal.json')
    if sha(OUT/OUTFILE)!=stamp['output']:raise ValueError('Use sealed predictions')
    data=read(OUTFILE)
    timeline=defaultdict(dict)
    for name,c in data['cameras'].items():
        for r in c['frames']:
            if r['day'] in data['test_days']:
                timeline[(int(name),r['day'])][r['minute']]=r
    table=[];triads=[]
    for three in combinations(VIEWS,3):
        loose,_,c1=keep(data['links'],three,False)
        strict,_,c2=keep(data['links'],three,True)
        triads.append(dict(views=three,weak=len(loose),guarded=len(strict),conflicts=[c1,c2]))
        for day in data['test_days']:
            frames = [timeline[c,day] for c in three]
            for ts in align_times(*frames):
                events = [frame[t] for frame,t in zip(frames,ts)]
                active = {(cam,i) for cam,r in zip(three,events) for i,_ in r['hits']}
                table.append(dict(cameras=three,day=day,minutes=ts,span=max(ts)-min(ts),
                         active=sorted(active),raw=sum(r['n'] for r in events),
                         local=len(active),weak=snapshot(active,loose),guarded=snapshot(active,strict)))
    dump(GROUPS,dict(triples=triads,table=table))
    summary=dict(seal=sha(OUT/GROUPS),parent=stamp['output'],
        code={f:sha(Path(__file__).with_name(f)) for f in ['parking_groups.py','public_score.py']},
        seconds=perf_counter()-started,triples=len(triads),with_tests=len({r['cameras'] for r in table}),
        same_minute=sum(row['span']==0 for row in table),sets=len(table),
        changes={m:sum(r[m]['reductions'] for r in table) for m in ['weak','guarded']})
    dump('parking-groups-seal.json',summary)
    print(summary)


if __name__=='__main__':
    run()
