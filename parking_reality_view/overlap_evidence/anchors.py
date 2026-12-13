"""Generate site positions from box recurrences only. No layout or references."""
from pathlib import Path
from statistics import mean
from time import perf_counter
import sys
import numpy as np
import psutil

from frozen import checked, MANIFEST, OLD, OUT, HERE, read, save, sha, NAMES, LOCAL
sys.path.insert(0,str(HERE.parent/'clock_geometry'))
import base
from parking_infer import locations, observe

SOURCE_SHA='c2efd091392ae0ff0b50164741094a23448ec05f376502da8cb965ec95be0456'
WEIGHTS='5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5'
SPLIT=3000
MINUTE=600
SEALED='anchors-private.json'


def check_source(video=False):
    proof=read(OLD/'source-local.json')
    if proof['source_sha']!=SOURCE_SHA or base.sha(base.GRID)!=proof['grid_sha']:
        raise ValueError('Site/grid input mismatch')
    if video and base.sha(base.source())!=SOURCE_SHA:raise ValueError('Recording changed')
    pts=OLD/'pts-local.npy'
    if sha(pts)!=proof['pts']:raise ValueError('Timestamp array changed')
    stamps=np.load(pts)
    if len(stamps)!=36920 or not np.all(np.diff(stamps)>0):raise ValueError('Invalid PTS')
    config=read(base.CACHE/'capture.json')
    for key,val in dict(imgsz=960,batch=3,quantize=16,confidence=.25,nms_iou=.60,
             weights_sha256=WEIGHTS,camera_keys=list(NAMES)).items():
        if config[key]!=val:raise ValueError('Detector changed: '+key)
    return stamps


def inputs():
    checked()
    p=OLD/'field-observations-local.json'
    if sha(p)!=read(OUT/MANIFEST)['field_inputs']:raise ValueError('Field observations changed')
    return read(p)['samples']


def fit(rows):
    if any(q['t']>=SPLIT for q in rows):
        raise ValueError('Future observation in initialization')
    if [q['t'] for q in rows]!=list(range(0,SPLIT,5)):
        raise ValueError('Need the full initialization grid')
    # The "day" field here indexes time BLOCKS, explicitly not independent dates.
    return {k:locations([dict(day=q['t']//MINUTE,boxes=q['by_camera_xyxy'][k])
                         for q in rows]).tolist() for k in ('1','2','3')}


def assignment(anchors,views):
    if set(views)!=set(anchors):raise ValueError('Incomplete cameras')
    result={}
    for k,a in anchors.items():
        hits=observe(views[k],np.asarray(a).reshape(-1,4))
        if len(set(i for i,j in hits))!=len(hits) or len(set(j for i,j in hits))!=len(hits):
            raise AssertionError('Non-exclusive hits')
        result[k]=hits
    return result


def sealed():
    proof=read(OUT/'anchors-seal.json')
    if sha(OUT/SEALED)!=proof['sealed'] or sha(Path(__file__))!=proof['program']:
        raise ValueError('Location stage changed')
    if proof['input']!=read(OUT/MANIFEST)['field_inputs']:raise ValueError('Different boxes')
    return read(OUT/SEALED)


def run():
    stamps=check_source(video=True)
    stream=inputs()
    seq=[r for r in stream if r['t']%5==0]
    train=[r for r in seq if r['t']<SPLIT]
    start=perf_counter()
    anchors=fit(train)
    init=perf_counter()-start
    elapsed=[]
    records=[]
    for row in seq:
        t=row['t']
        frame=int(np.searchsorted(stamps,t/10+1e-8,side='right'))-1
        assert frame>=0 and -.0000001<=t/10-stamps[frame]<.04
        s=perf_counter()
        hits=assignment(anchors,row['by_camera_xyxy'])
        elapsed.append((perf_counter()-s)*1e3)
        records.append(dict(t=t,frame=frame,held=t>=SPLIT,hits=hits,
                      raw={k:len(v) for k,v in row['by_camera_xyxy'].items()}))
    post=[r for r in records if r['held']]
    assert len(post)==1861
    save(OUT/SEALED,dict(anchors=anchors,records=records))
    stats={}
    for k,c in zip(anchors,NAMES,strict=True):
        train_support=[{r['t']//MINUTE for r in records if not r['held'] and
                        any(i==j for i,_ in r['hits'][k])} for j in range(len(anchors[k]))]
        after=[len(r['hits'][k]) for r in post]
        used={i for r in post for i,_ in r['hits'][k]}
        stats[c]=dict(locations=len(anchors[k]),initial_observations=len(train),
            assigned_in_three_blocks=sum(len(t)>=3 for t in train_support),
            used_after_initialization=len(used),mean_active=mean(after),
            raw=sum(r['raw'][k] for r in post),assigned=sum(after),
            unassigned=sum(r['raw'][k] for r in post)-sum(after))
    proof=dict(input=read(OUT/MANIFEST)['field_inputs'],program=sha(Path(__file__)),
          fitter=sha(HERE.parent/'clock_geometry'/'parking_infer.py'),sealed=sha(OUT/SEALED),
          source=SOURCE_SHA,weights=WEIGHTS,init_s=init,inference_grid_hz=2,
          init_length_s=SPLIT/10,init_n=len(train),online_n=len(post),summary=stats,
          update_cpu_ms_p50_p95_p99=np.percentile(elapsed[len(train):],[50,95,99]).tolist(),
          ram_peak_mib=psutil.Process().memory_info().peak_wset/2**20,
          people_or_tracking_ids=None,cross_view_identity=None,physical_map=None)
    save(OUT/'anchors-seal.json',proof)
    print(proof)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    run()
