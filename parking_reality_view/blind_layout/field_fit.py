"""Reuse the fixed estimator on archived image positions, without operator or evaluation coordinates."""
from itertools import combinations
from time import perf_counter
from pathlib import Path
import os
import cv2
import psutil

from storage import LOCAL, SRC, ROOT, sha, code, save, read, private_dir
from layout import SHAPE, fit, groups

CLOCK = Path(os.environ.get('CLOCK_GEOMETRY',LOCAL/'ParkingClockGeometry'))
SITE = Path(os.environ.get('OVERLAP_EVIDENCE',LOCAL/'ParkingOverlapEvidence'))
REPORTS = SRC.parent/'reports'
SOURCE = {
    'parking':(CLOCK/'parking-inference-local.json','clock-geometry','parking-seal','output'),
    'repeat':(SITE/'anchors-private.json','overlap-evidence','anchors-seal','sealed'),
    'first':(CLOCK/'field-observations-local.json','clock-geometry','field-coverage','record_hash'),
    'trios':(CLOCK/'three-local.json','clock-geometry','three-seal','sealed'),
}
FITCODE=('layout.py','field_fit.py','storage.py')
OUT = ROOT/'real-private.json'


def checked(key):
    file,study,proof,field=SOURCE[key]
    h=sha(file)
    if h!=read(REPORTS/study/'metrics'/(proof+'.json'))[field]:
        raise ValueError('Parent result changed '+key)
    return read(file),h


def prepare(boxes, mode):
    return [[(x+z)*.5*SHAPE[0],(w if mode=='bottom' else (y+w)*.5)*SHAPE[1]]
            for x,y,z,w in boxes]


def allpairs(boxes):
    models={}
    for mode in ('bottom','center'):
        coords = {int(c):prepare(v,mode) for c,v in boxes.items()}
        solved={}
        for i,j in combinations(sorted(coords),2):
            proposal=fit(coords[i],coords[j])
            proposal['sizes']=[len(coords[i]),len(coords[j])]
            solved[str(i)+'-'+str(j)] = proposal
        models[mode]=solved
        print('Processed',mode,len(solved),flush=True)
    return models


def restrict(views, models, active):
    """A fixed correspondence may participate only if its exact endpoints were observed."""
    live = set(map(tuple,active))
    edges=[]
    for x,y in combinations(views,2):
        obj=models[str(x)+'-'+str(y)]
        edges.append([[i,j] for i,j in obj.get('pairs',[]) if (x,i) in live and (y,j) in live])
    joins,bad = groups(edges)
    global_edges=[[[views[c],i],[views[d],j]] for group in joins for (c,i),(d,j) in combinations(group,2)]
    return dict(edges=global_edges,count=len(live)-sum(len(group)-1 for group in joins),
                abstained=len(bad))


def run():
    private_dir()
    cv2.setNumThreads(1)
    start=perf_counter()
    specs={}
    x,specs['first']=checked('first')
    front=x['samples'][0]
    assert front['t']==0
    repeat,specs['repeat']=checked('repeat')
    field = dict(first=allpairs(front['by_camera_xyxy']), repeat=allpairs(repeat['anchors']))
    stage=perf_counter()
    public,specs['parking']=checked('parking')
    assert len(public['fit_days'])==15
    models=allpairs({k:s['centers'] for k,s in public['cameras'].items()})
    candidate_seal=save(ROOT/'real-candidates-private.json',dict(field=field,models=models))
    triples,specs['trios']=checked('trios')
    # Skip all historical count estimates when reading the saved observation schedule.
    queries=[(s['cameras'],s['active']) for s in triples['table']]
    predictions={mode:[restrict(c,models[mode],locs) for c,locs in queries] for mode in models}
    digest=save(OUT,dict(field=field,models=models,predictions=predictions))
    stamp=dict(parents=specs, sources=code(*FITCODE), candidate_seal=candidate_seal, sealed=digest,
            field_seconds=stage-start, public_seconds=perf_counter()-stage,
            queries=len(queries), total_pairs=36, peak_mib=psutil.Process().memory_info().peak_wset/2**20)
    save(ROOT/'real-seal.json',stamp)
    print(stamp)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    run()
