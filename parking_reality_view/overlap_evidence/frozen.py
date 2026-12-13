"""Convert only the previous study's detection cache into count-only inputs.

No thresholds, dates, camera correspondences, slot annotations or historical numbers here.
"""
from pathlib import Path
from hashlib import sha256
import json
import os

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'reports'/'clock-geometry'/'metrics'
REPORT=HERE.parent/'reports'/'overlap-evidence'
LOCAL=Path(os.environ.get('LOCALAPPDATA',Path.home()))
OUT=Path(os.environ.get('OVERLAP_EVIDENCE',LOCAL/'ParkingOverlapEvidence'))
OLD=Path(os.environ.get('CLOCK_GEOMETRY',LOCAL/'ParkingClockGeometry'))
SNAP='counts-private.json'
MANIFEST='inputs.json'
NAMES=('top_left','bottom_left','bottom_right')


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def save(file,data):
    file.parent.mkdir(parents=True,exist_ok=True)
    partial=file.with_suffix(file.suffix+'.partial')
    partial.write_text(json.dumps(data,allow_nan=False,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    os.replace(partial,file)


def get_inputs():
    cfg=read(PREV/'field-coverage.json')
    src=LOCAL/'ParkingMovingCount'/'aisle'/'detections.jsonl'
    source=OLD/'field-observations-local.json'
    if sha(src)!=cfg['cache_hash'] or sha(source)!=cfg['record_hash']:
        raise ValueError('Detector inputs do not match the frozen comparison')
    expected=read(source)
    assert expected['views']==list(NAMES)
    records=expected['samples']
    grid={q['t']:[len(q['by_camera_xyxy'][str(c)]) for c in (1,2,3)] for q in records}
    if len(grid)!=len(records) or len(grid)!=cfg['unique_ticks']:raise ValueError('Unexpected grid')
    raw=[json.loads(line) for line in src.read_text(encoding='utf8').splitlines()]
    assert len(raw)==len(records)
    for (tick,views),snap in zip(raw,records,strict=True):
        assert snap['t']==tick and len(views)==3
        for i,v in enumerate(views,1):
            assert [[x/864.,y/486.,w/864.,h/486.] for x,y,w,h,*_ in v]==snap['by_camera_xyxy'][str(i)]
    views={}
    for fps in (2,5):
        t={k:v for k,v in grid.items() if k%(10//fps)==0}
        assert list(t)==list(range(0,12301,10//fps))
        views[fps]=[t[j*10] for j in range(0,1231,10)]
    assert views[2]==views[5] and len(views[2])==124
    stamp=read(PREV/'three-seal.json')
    pub=OLD/'three-local.json'
    assert sha(pub)==stamp['sealed']
    # Consume no labels here. Filter the public data only at the scoring stage.
    save(OUT/SNAP,dict(ticks=list(range(0,1231,10)),inputs=views[2]))
    proof=dict(field_inputs=cfg['record_hash'],raw=cfg['cache_hash'],counts=sha(OUT/SNAP),
        site_times=len(views[2]),identical_2_5=True,code=sha(Path(__file__)),
        positions_reconciled=cfg['boxes'],public=sha(pub),public_snapshots=stamp['samples'],
        vehicle_ids=None,unique_prediction=None,facility_total=None)
    save(OUT/MANIFEST,proof)
    print(proof)


def checked():
    proof=read(OUT/MANIFEST)
    if (proof['code']!=sha(Path(__file__)) or sha(OUT/SNAP)!=proof['counts'] or
        sha(OLD/'three-local.json')!=proof['public']):raise ValueError('Input seal changed')
    return read(OUT/SNAP)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    get_inputs()
