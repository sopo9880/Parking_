"""Exactly three camera streams, with common per-view work cached across all triplets."""
from itertools import combinations
from pathlib import Path
from time import perf_counter
from collections import defaultdict
import json
import sys
import psutil
import numpy as np

from base import CACHE, OUT, dump, read, sha
from parking_infer import FEATURES, VIEWS
from parking_groups import GROUPS, align_times
from three import camera, cameras_pair, assemble, fit, infer, validate, DAYS
from site_trial import REFERENCE

PREDICTED='three-local.json'


def trial():
    start=perf_counter()
    if sha(OUT/FEATURES)!=read('parking-detector.json')['sha_cache']:
        raise ValueError('Mismatched detections')
    data=validate(read(FEATURES))
    days=sorted({e['day'] for e in data})
    dev=days[:DAYS]
    test=days[DAYS:]
    inputs=defaultdict(dict)
    for r in data:
        if r['day'] in test:
            inputs[r['cam'],r['day']][r['minute']]=r
    nodes={j:camera(data,dev,j) for j in VIEWS}
    print('built camera-local positions',flush=True)
    candidates={(i,j):cameras_pair(nodes[i],nodes[j]) for i,j in combinations(VIEWS,2)}
    print('computed independent camera pairs',flush=True)
    training=perf_counter()-start
    table=[];models={};lat=[]
    for tri in combinations(VIEWS,3):
        pairs={p:candidates[p] for p in combinations(tri,2)}
        m=assemble({c:nodes[c] for c in tri},pairs,dev)
        key='-'.join(map(str,tri))
        models[key]=m
        for day in test:
            frames=[inputs[c,day] for c in tri]
            for stamp in align_times(*frames):
                obs=[f[t] for f,t in zip(frames,stamp)]
                t0=perf_counter()
                result=infer(m,obs)
                lat.append((perf_counter()-t0)*1000)
                active=sorted((p['camera'],p['anchor']) for p in result['active_locations'])
                n=result['candidate_location_count']
                table.append(dict(cameras=tri,day=day,minutes=stamp,span=result['span_minutes'],
                        active=active,raw=result['raw_box_sum'],local=len(active),
                        guarded=dict(count=n,reductions=len(active)-n,edges=result['active_links'])))
    print('prepared sealed selection',len(table),flush=True)
    # Assert that a completely independent single 3-view build produces exactly the same model.
    probe=fit([r for r in data if r['cam'] in (1,2,3) and r['day'] in dev])
    if probe!=models['1-2-3']:raise ValueError('Unexpected information from other cameras')
    dump(PREDICTED,dict(models=models,table=table))
    dump('three-seal.json',dict(sealed=sha(OUT/PREDICTED),source=sha(OUT/FEATURES),
         code={p:sha(Path(__file__).with_name(p)) for p in ['three.py','three_trial.py','parking_infer.py','parking_groups.py']},
         independent_build=True,triples=len(models),samples=len(table),seconds=perf_counter()-start,
         precompute_s=training,update_ms=np.quantile(lat,[.5,.95,.99]),
         peak_MiB=psutil.Process().memory_info().peak_wset/2**20))
    print('sealed',len(table),round(perf_counter()-start,2),flush=True)


def field():
    source=CACHE/'detections.jsonl'
    if sha(source)!=REFERENCE:raise ValueError('Unexpected field input')
    # A single recording fits in one observation day. Duplicating it would fabricate repeated days.
    records=[]
    counts=[]; ticks=[]
    for line in source.read_text(encoding='utf8').splitlines():
        tick,streams=json.loads(line)
        observations={}
        for index,boxes in enumerate(streams):
            a=np.asarray(boxes).reshape(-1,6)
            observations[str(index+1)]=(a[:,:4]/[864.,486.,864.,486.]).tolist()
        records.append(dict(t=tick,by_camera_xyxy=observations))
        counts.append([len(a) for a in streams])
        ticks.append(tick)
    # No timestamp or location is claimed beyond the source-relative video timeline.
    nominal_minutes={t//600 for t in ticks}
    n_days=1
    local='field-observations-local.json'
    dump(local, dict(views=['top_left','bottom_left','bottom_right'],tick_s=.1,
         status='insufficient_dates',samples=records,links=None,unique_vehicles=None,facility_total=None))
    freq={}
    for fps in (2,5):
        sub=np.array(counts)[np.array(ticks)%(10//fps)==0]
        if len(sub)!=fps*1230+1:raise ValueError('Missing observation')
        freq[str(fps)]=dict(instants=len(sub),per_view_boxes=sub.sum(0),sum_observation_boxes=sub.sum(),
              mean_boxes=sub.mean(0),mean_sum=sub.sum(1).mean(),
              # Logical limits only under perfect detection of all visible targets and no within-view duplicates.
              min_mean_if_perfect=sub.max(1).mean(),width_mean_if_perfect=(sub.sum(1)-sub.max(1)).mean())
    dump('field-coverage.json',dict(frequencies=freq,days=n_days,minutes_visited=len(nominal_minutes),
         date_eligible=n_days>=DAYS,days_in_protocol=DAYS,actual_vehicle_count=None,eligible_unique_accuracy=None,
         global_locations=None,cache_hash=REFERENCE,unique_ticks=len(records),boxes=sum(map(sum,counts)),
         record_hash=sha(OUT/local)))
    print('field',len(records),sum(map(sum,counts)),'1 date only; no fusion candidate')


if __name__=='__main__':
    for stage in sys.argv[1:]:
        {'trial':trial,'field':field}[stage]()
