"""Re-label only the display channels, without changing the detection or matching policy."""
from collections import defaultdict
from dataclasses import replace
from itertools import combinations, permutations
from pathlib import Path
from time import perf_counter

from base import OUT, dump, read, sha
from parking_infer import FEATURES, VIEWS
from parking_groups import align_times, snapshot
from three import camera, cameras_pair, assemble, validate, DAYS
from three_trial import PREDICTED

ORDER='order-local.json'
OPTIONS=list(permutations((1,2,3)))


def time_only(tri,alias,days,available):
    # Sort using local camera IDs; then map back to original labels before comparing.
    rank=sorted(range(3),key=lambda i:alias[i])
    reorder=[rank.index(i) for i in range(3)]
    return {(day,tuple(times[i] for i in reorder)) for day in days
        for times in align_times(*(available[tri[i],day] for i in rank))}


def edges(raw):
    return [(tuple(a),tuple(b)) for a,b in raw]


def run():
    start=perf_counter()
    stamp=read('three-seal.json')
    if sha(OUT/PREDICTED)!=stamp['sealed'] or sha(OUT/FEATURES)!=stamp['source']:
        raise ValueError('Only use the sealed source')
    original=read(PREDICTED)
    data=validate(read(FEATURES))
    days=sorted({e['day'] for e in data})
    dev=days[:DAYS];test=days[DAYS:]
    available=defaultdict(list)
    for r in data:
        if r['day'] in test:available[r['cam'],r['day']].append(r['minute'])
    by_camera={v:camera(data,dev,v) for v in VIEWS}
    grouped=defaultdict(list)
    for idx,x in enumerate(original['table']):grouped[tuple(x['cameras'])].append(idx)
    cache={}
    for i,j in combinations(VIEWS,2):
        for a,b in permutations((1,2,3),2):
            cache[i,j,a,b]=cameras_pair(replace(by_camera[i],index=a),replace(by_camera[j],index=b))
        if len(cache)%36==0:print(len(cache),'of 216 pair calculations',flush=True)
    rows=[]
    for tri in combinations(VIEWS,3):
        key='-'.join(map(str,tri))
        indices=grouped[tri]
        reference=original['models'][key]
        frames={(original['table'][i]['day'],tuple(original['table'][i]['minutes'])) for i in indices}
        for alias in OPTIONS:
            renumber=dict(zip(tri,alias))
            selection={(a,b):cache[a,b,renumber[a],renumber[b]] for a,b in combinations(tri,2)}
            model=assemble({i:by_camera[i] for i in tri},selection,dev)
            assert model['locations']==reference['locations']
            links=edges(model['retained'])
            if alias==tri:assert model==reference
            counts=[]
            for i in indices:
                point=original['table'][i]
                counts.append(snapshot({tuple(x) for x in point['active']},links)['count'])
            times=time_only(tri,alias,test,available)
            if alias==(1,2,3):assert times==frames
            rows.append(dict(key=key,alias=alias,indices=indices,edges=links,counts=counts,
                             added=len(times-frames),removed=len(frames-times)))
    dump(ORDER,rows)
    stamp=dict(predictions=stamp['sealed'],output=sha(OUT/ORDER),code=sha(Path(__file__)),
        arrangements=len(rows),counts=sum(len(q['counts']) for q in rows),seconds=perf_counter()-start)
    dump('order-seal.json',stamp)
    print(stamp)


if __name__=='__main__':run()
