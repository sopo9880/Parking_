"""Change either the number of initialization dates or the number of source pixels."""
import sys
from time import perf_counter
from pathlib import Path
import numpy as np
from itertools import combinations
from collections import defaultdict

from base import OUT,read,sha,dump
from parking_groups import align_times
from parking_infer import VIEWS, FEATURES, SEED, N_SHUFFLE, locations, observe, timings, residual, mutual, matrix, max_statistic
from three import Camera, assemble, infer, validate
from reduced import REDUCED

MODES={'eight':(FEATURES,8),'reduced':(REDUCED,15)}


def camera_data(rows, train_dates, view):
    data=[r for r in rows if r['cam']==view and r['day'] in train_dates]
    anchors=locations(data)
    hit=[dict(day=r['day'],minute=r['minute'],hits=observe(r['boxes'],anchors)) for r in data]
    s,v=timings(hit,train_dates,len(anchors))
    cut=len(train_dates)//2
    vectors=tuple(residual(s[z],v[z]) for z in (slice(None), slice(None,cut), slice(cut,None)))
    return Camera(view,anchors,vectors)


def run(mode):
    t0=perf_counter()
    src,n=MODES[mode]
    expected=(read('reduced.json')['cached'] if src==REDUCED else read('parking-detector.json')['sha_cache'])
    if sha(OUT/src)!=expected:raise ValueError('Different cache')
    frames=validate(read(src))
    dates=sorted(set(x['day'] for x in frames))
    training=dates[:n]; holdout=dates[15:]
    assert len(dates)==23 and not set(training)&set(holdout)
    cameras={c:camera_data(frames,training,c) for c in VIEWS}
    rng=np.random.default_rng(SEED)
    perms={c:rng.random((N_SHUFFLE,n)).argsort(axis=1) for c in VIEWS}
    hypotheses={}
    print('anchors',mode,[len(a.boxes) for a in cameras.values()],flush=True)
    for i,j in combinations(VIEWS,2):
        p,q=cameras[i].traces,cameras[j].traces
        scores=[matrix(a,b) for a,b in zip(p,q)]
        valid=np.logical_and.reduce(list(map(mutual,scores)))
        proposed=[(int(u),int(v),float(scores[0][u,v])) for u,v in zip(*np.where(valid))]
        hypotheses[i,j]=(proposed,max_statistic(p[0],q[0],perms[i],perms[j]))
    later=defaultdict(dict)
    for r in frames:
        if r['day'] in holdout:later[(r['cam'],r['day'])][r['minute']]=r
    retained=set()
    table=[]
    for tri in combinations(VIEWS,3):
        model=assemble({c:cameras[c] for c in tri},{k:hypotheses[k] for k in combinations(tri,2)},training)
        retained.update((tuple(a),tuple(b)) for a,b in model['retained'])
        for date in holdout:
            rows=[later[c,date] for c in tri]
            for stamp in align_times(*rows):
                result=infer(model,[f[t] for f,t in zip(rows,stamp)])
                active=[(a['camera'],a['anchor']) for a in result['active_locations']]
                table.append(dict(cameras=tri,day=date,minutes=stamp,raw=result['raw_box_sum'],
                    active=active,local=len(active),guarded=dict(count=result['candidate_location_count'],
                    edges=result['active_links'])))
    path=mode+'-trial-local.json'
    dump(path,dict(positions={str(c):r.boxes for c,r in cameras.items()},
                    associations=[dict(a=a,b=b) for a,b in sorted(retained)],
                    test_days=holdout,table=table))
    info=dict(input_hash=expected,seal=sha(OUT/path),code=sha(Path(__file__)),
              days=n,sets=len(table),elapsed_s=perf_counter()-t0)
    dump(mode+'-trial-seal.json',info)
    print(mode,len(retained),len(table),round(info['elapsed_s'],2))


def score():
    from decomposition import split
    from parking_score import load, match, metrics, location_links
    from three_trial import PREDICTED
    for mode in MODES:
        path=OUT/(mode+'-trial-local.json')
        if sha(path)!=read(mode+'-trial-seal.json')['seal']:raise ValueError('Recheck inference')
    if sha(OUT/PREDICTED)!=read('three-seal.json')['sealed']:raise ValueError('Recheck reference')
    keys=lambda table:[(r['cameras'],r['day'],r['minutes']) for r in table]
    expected=keys(read(PREDICTED)['table'])
    boxes,labels=load()
    record={}
    for mode in MODES:
        r=read(mode+'-trial-local.json')
        if keys(r['table'])!=expected:raise ValueError('Mismatched picture bundles')
        mapping={c:match(r['positions'][str(c)],boxes[c])[0] for c in VIEWS}
        relations=location_links(r['associations'],mapping,boxes)
        measures=[]
        for row in r['table']:
            refs=[(c,row['day'],t) for c,t in zip(row['cameras'],row['minutes'])]
            if any(k not in labels for k in refs):continue
            act=split(row,[labels[k] for k in refs],mapping,'guarded')
            measures.append(dict(act,day=row['day'],local=row['local'],raw=row['raw']))
        def count(data,method):
            return metrics([a[method] for a in data],[a['truth'] for a in data])
        scores={k:count(measures,k) for k in ['raw','local','total','known_count']}
        errors={k:sum(a[k] for a in measures) for k in ['collapsed_different','remaining_duplicates',
            'correct_collapse','missed_occupied','unknown_only','unverified_collapse']}
        dates=[count([a for a in measures if a['day']==d],'total')['mae'] for d in r['test_days']]
        record[mode]=dict(anchors=sum(map(len,r['positions'].values())),scores=scores,
            assigned=sum(map(len,mapping.values())),links=relations,totals=errors,daily_mae=dates)
        print(mode,relations,[(k,round(v['mae'],4)) for k,v in scores.items()],errors)
    dump('burden.json',record)


if __name__=='__main__':
    for task in sys.argv[1:]:
        if task=='score':score()
        else:run(task)
