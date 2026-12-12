"""No-layout parking location model, for exactly three anonymous detector streams.

Input boxes are normalized xyxy. Model snapshots are local research data.
The returned groups describe locations only; no cross-camera vehicle identities are asserted.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from base import dump
from parking_infer import (SEED, N_SHUFFLE, locations, observe, timings,
                           residual, matrix, mutual, max_statistic)
from parking_groups import keep, snapshot

VERSION='repeated-location-1'
DAYS=15


def parse(record):
    """Validate camera, calendar, and coordinates. No spot/identity/occupancy fields accepted."""
    if set(record)!= {'cam','day','minute','boxes'}:
        raise ValueError('Expected cam, day, minute, boxes')
    c,day,t=record['cam'],record['day'],record['minute']
    if type(c) is not int or c<1 or type(t) is not int or not 0<=t<1440:
        raise ValueError('Need a positive integer view and a minute of day')
    if date.fromisoformat(day).isoformat()!=day:
        raise ValueError('day must be YYYY-MM-DD')
    raw=np.asarray(record['boxes'],float)
    if raw.shape==(0,):raw=raw.reshape(0,4)
    if raw.ndim!=2 or raw.shape[1] not in (4,6):
        raise ValueError('Expected normalized xyxy, optionally confidence and class')
    b=raw[:,:4]
    if (not np.isfinite(b).all() or np.any(b<0) or np.any(b>1) or np.any(b[:,:2]>=b[:,2:])):
        raise ValueError('Out-of-range or degenerate xyxy')
    return dict(cam=c,day=day,minute=t,boxes=b.tolist())


def validate(rows):
    data=[parse(r) for r in rows]
    data.sort(key=lambda r:(r['day'],r['minute'],r['cam']))
    if len({(r['cam'],r['day'],r['minute']) for r in data})!=len(data):
        raise ValueError('Use a single observation per camera at a given minute')
    return data


def day_permutations(view):
    # Each source gets the same stream whether its peers have been supplied or not.
    bit=np.random.PCG64(SEED)
    bit.advance((view-1)*N_SHUFFLE*DAYS)
    return np.random.Generator(bit).random((N_SHUFFLE,DAYS)).argsort(axis=1)


@dataclass
class Camera:
    index:int
    boxes:np.ndarray
    traces:tuple


def camera(rows, days, index):
    p=[r for r in rows if r['cam']==index and r['day'] in days]
    if len(set(r['day'] for r in p))!=DAYS:
        raise ValueError('Need 15 different dates for each view')
    anchors=locations(p)
    observed=[dict(day=r['day'],minute=r['minute'],hits=observe(r['boxes'],anchors)) for r in p]
    x,v=timings(observed,days,len(anchors))
    features=tuple(residual(x[sl],v[sl]) for sl in (slice(None),slice(0,7),slice(7,None)))
    return Camera(index,anchors,features)


def cameras_pair(a,b):
    scores=[matrix(p,q) for p,q in zip(a.traces,b.traces)]
    common=np.logical_and.reduce([mutual(s) for s in scores])
    candidates=[(int(i),int(j),float(scores[0][i,j])) for i,j in zip(*np.where(common))]
    null=max_statistic(a.traces[0],b.traces[0],day_permutations(a.index),day_permutations(b.index))
    return candidates,null


def assemble(cams,pairs,days):
    views=sorted(cams)
    if len(views)!=3 or set(combinations(views,2))!=set(pairs):
        raise ValueError('Use only three camera sources and their three pairs')
    null=np.maximum(0.,np.maximum.reduce([x[1] for x in pairs.values()]))
    connections=[]
    for (a,b),(proposals,_) in pairs.items():
        for i,j,s in proposals:
            p=(1+np.count_nonzero(null>=s-1.e-12))/(1+N_SHUFFLE)
            if p<=.05:
                connections.append(dict(a=[a,i],b=[b,j],guarded=True,adjusted_p=p))
    valid,_,conflicts=keep(connections,views,True)
    return dict(version=VERSION,views=views,days=days,
                locations={str(c):cams[c].boxes.tolist() for c in views},
                retained=[[list(a),list(b)] for a,b in sorted(valid)],conflicts=conflicts,
                nominees=connections,stamp='candidate_location_only')


def fit(rows):
    data=validate(rows)
    views=sorted(set(x['cam'] for x in data))
    if len(views)!=3:raise ValueError('Provide exactly three views')
    dates=[set(r['day'] for r in data if r['cam']==c) for c in views]
    days=sorted(set.intersection(*dates))[:DAYS]
    if len(days)<DAYS:
        return dict(version=VERSION,views=views,days=days,stamp='insufficient_dates')
    models={c:camera(data,days,c) for c in views}
    pairs={(a,b):cameras_pair(models[a],models[b]) for a,b in combinations(views,2)}
    return assemble(models,pairs,days)


def infer(model, records):
    if model['version']!=VERSION:raise ValueError('Check model version')
    data=sorted(validate(records),key=lambda r:r['cam'])
    if [r['cam'] for r in data]!=model['views'] or len(set(r['day'] for r in data))!=1:
        raise ValueError('Need one observation from each view on the same date')
    views={str(r['cam']):r['boxes'] for r in data}
    spread=int(np.ptp([r['minute'] for r in data]))
    result=dict(by_camera_xyxy=views,raw_box_sum=sum(map(len,views.values())),
         active_locations=None,active_links=None,candidate_location_count=None,
         unique_vehicles=None,facility_total=None,physical_xy=None,span_minutes=spread)
    if model['stamp']!='candidate_location_only':
        return dict(result,status=model['stamp'])
    if data[0]['day']<=max(model['days']):
        raise ValueError('Use later dates for live evaluation')
    if spread>5:return dict(result,status='asynchronous')
    hits={}
    for row in data:
        c=row['cam']
        targets=np.asarray(model['locations'][str(c)]).reshape(-1,4)
        hits.update({(c,k):j for k,j in observe(row['boxes'],targets)})
    edges=[(tuple(a),tuple(b)) for a,b in model['retained']]
    combined=snapshot(set(hits),edges)
    active=[dict(camera=c,anchor=i,box=j) for (c,i),j in sorted(hits.items())]
    return dict(result,status='research_estimate' if edges else 'no_verified_overlap',
         active_locations=active, active_links=combined['edges'], candidate_location_count=combined['count'],
         unmatched_boxes=result['raw_box_sum']-len(hits))


def save_local(target, data):
    if target.exists():raise FileExistsError('Use a new local output path')
    target.parent.mkdir(parents=True,exist_ok=True)
    dump(target.name,data,target.parent)


def main():
    p=argparse.ArgumentParser(description='Offline research tool, no raw pictures and no upload')
    p.add_argument('task',choices=['build','snapshot'])
    p.add_argument('observations',type=Path,help='one JSON object per line')
    p.add_argument('model',type=Path,help='local JSON model')
    p.add_argument('--out',type=Path,help='local snapshot JSON')
    args=p.parse_args()
    rows=[json.loads(s) for s in args.observations.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    if args.task=='build':
        m=fit(rows)
        save_local(args.model,m)
        print(m['stamp'],len(m['days']))
    else:
        if args.out is None:p.error('Use --out to store private detections locally')
        result=infer(json.loads(args.model.read_bytes()),rows)
        save_local(args.out,result)
        print(result['status'])


if __name__=='__main__':
    main()
