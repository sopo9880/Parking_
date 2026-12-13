"""Past-only replay or line-stream observation from normalized detections.

No history, operator positions, camera relationships, labels or facility counts.
Run from this directory. The output contains private geometry. Do not publish it.
"""
import json
from pathlib import Path
import argparse
import sys
from time import perf_counter
import numpy as np

from anchors import assignment, fit, SPLIT
from frozen import HERE, OUT, save

VIEWS=('1','2','3')


def validate(sample):
    if set(sample)!=set(('t','by_camera_xyxy')):
        raise ValueError('Use frame ticks and normalized detections only')
    if type(sample['t']) is not int or sample['t']<0 or sample['t']%5:
        raise ValueError('Ticks are tenths of seconds on a 2 FPS grid')
    raw=sample['by_camera_xyxy']
    if not isinstance(raw,dict) or set(raw)!=set(VIEWS):raise ValueError('Need three views')
    views={}
    for c in VIEWS:
        if raw[c] is None:
            views[c]=None
            continue
        if not isinstance(raw[c],list):
            raise ValueError('Expected a list or null')
        if any(not isinstance(b,list) or len(b)!=4 or any(type(z) not in (float,int) for z in b)
               for b in raw[c]):raise ValueError('Exactly four numbers per box')
        boxes=np.array(raw[c],float).reshape(-1,4)
        if (not np.isfinite(boxes).all() or (boxes<0).any() or (boxes>1).any()
            or (boxes[:,:2]>=boxes[:,2:]).any()):raise ValueError('Invalid normalized coordinates')
        views[c]=boxes.tolist()
    return sample['t'],views


class Observation:
    """One fixed camera configuration. Start a new observation if any view changes."""
    def __init__(self):
        self.pending=[]
        self.anchors=None
        self.next_tick=0
        self.fit_seconds=None

    def step(self,sample):
        t,views=validate(sample)
        if t<self.next_tick:raise ValueError('Repeated or earlier frame')
        if self.anchors is None and (t!=self.next_tick or (t<SPLIT and any(x is None for x in views.values()))):
            raise ValueError('Initialization needs the complete 2 FPS observation grid')
        start=(t==SPLIT)
        if t<SPLIT:
            self.pending.append(dict(t=t,by_camera_xyxy=views))
        if start:
            before=perf_counter()
            self.anchors=fit(self.pending)
            self.fit_seconds=perf_counter()-before
            self.pending.clear()
        raw={c:v for c,v in views.items() if v is not None}
        assigned=assignment({c:self.anchors[c] for c in raw},raw) if self.anchors else {}
        out={}
        for c,boxes in views.items():
            if boxes is None:
                out[c]=dict(status='NO_FRAME',boxes=None,hits=None,detections=None,active_positions=None)
            else:
                hits=assigned.get(c)
                out[c]=dict(status='OBSERVED',boxes=boxes,hits=hits,detections=len(boxes),
                    active_positions=len(hits) if hits is not None else None)
        item=dict(t=t,stage='collecting' if t<SPLIT else 'fixed_map',by_camera=out,
             skipped_steps=(t-self.next_tick)//5,
             coobserved_box_sum=sum(len(v) for v in raw.values()) if len(raw)==3 else None,
             unique_vehicles=None,physical_xy=None,facility_total=None)
        if start:item['repeated_positions_xyxy']={c:[v.copy() for v in z] for c,z in self.anchors.items()}
        self.next_tick=t+5
        return item


def check_replay():
    from anchors import inputs,sealed
    recorded=sealed()
    state=Observation()
    n=0
    n_obs=0
    lat=[]
    for x,o in zip((s for s in inputs() if not s['t']%5),recorded['records'],strict=True):
        before=perf_counter()
        result=state.step(x)
        elapsed=(perf_counter()-before)*1000
        n+=1
        assert result['skipped_steps']==0 and result['t']==o['t']
        if x['t']<SPLIT:
            assert state.anchors is None and 'repeated_positions_xyxy' not in result
        if x['t']==SPLIT:
            assert result['repeated_positions_xyxy']==recorded['anchors'] and not state.pending
        if x['t']>SPLIT:lat.append(elapsed)
        for c in VIEWS:
            a=result['by_camera'][c]
            assert a['detections']==o['raw'][c]
            assert a['hits']==(o['hits'][c] if o['held'] else None)
            if o['held']:n_obs+=1
    summary=dict(samples=n,camera_observations_checked=n*3,online_camera_assignments=n_obs,
              same_as_sealed=True,before_ready_positions_sent=0,initialization_s=state.fit_seconds,
              update_ms_p50_p95_p99=np.percentile(lat,[50,95,99]).tolist())
    save(OUT/'replay.json',summary)
    print(summary)


def stream(source,dest):
    where=dest.resolve()
    if where.is_relative_to(HERE.parents[1]) or any((q/'.git').exists() for q in where.parents):
        raise ValueError('Keep the stream outside version control')
    if dest.exists():raise FileExistsError('Choose a new output')
    state=Observation()
    dest.parent.mkdir(parents=True,exist_ok=True)
    with source.open('r',encoding='utf-8-sig') as src, dest.open('x',encoding='utf8') as dst:
        for line in src:
            out=state.step(json.loads(line))
            dst.write(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')
            dst.flush()
    if not state.next_tick:raise ValueError('No source records')
    print('ticks processed until',state.next_tick-5,'map ready',state.anchors is not None)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser()
    p.add_argument('--check-replay',action='store_true')
    p.add_argument('--source',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.check_replay and not a.source and not a.output:check_replay()
    elif a.source and a.output and not a.check_replay:stream(a.source,a.output)
    else:p.error('Use --source with --output, or --check-replay')
