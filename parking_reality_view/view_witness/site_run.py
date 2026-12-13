"""Local field observation only. No labels, operator geometry, or detector changes."""
import os
import re
import subprocess
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import cv2 as cv
import psutil

from record import HERE, LAB, METRICS, PROJECT, digest, program, read, write, prepare
from witness import POLICIES, compare_local, decide
sys.path.insert(0,str(PROJECT/'overlap_evidence'))
from anchors import base, sealed, inputs, check_source, WEIGHTS, SPLIT
import exact

PART = LAB/'panels-private.json'
STAMP = LAB/'panels-seal.json'
PREV = METRICS.parents[1]/'overlap-evidence'/'metrics'
CODE = ('site_run.py','witness.py','record.py','LOCAL_ko.md')


def joined(stamps):
    saved=sealed()
    locked=read(PREV/'exact-seal.json')
    if digest(exact.OUT/exact.CACHE)!=locked['sealed'] or digest(exact.OUT/'times-private.json')!=locked['timing']:
        raise ValueError('Prior observation keys changed')
    old=read(exact.OUT/exact.CACHE)
    times=read(exact.OUT/'times-private.json')
    assert len(times)==42 and times==[r['frame'] for r in old]
    assert digest(Path(exact.__file__))==locked['program']
    assert digest(exact.OUT/'anchors-private.json')==locked['parent']
    assert tuple(exact.SIZE)==(864,486) and exact.PARAMS==locked['params']
    stream={r['t']:r['by_camera_xyxy'] for r in inputs()}
    grid={r['frame']:r for r in saved['records'] if r['t']%100==0}
    assert len(grid)==124 and sorted(r['t'] for r in grid.values())==list(range(0,12301,100))
    rows={}
    for frame,r in grid.items():
        assert frame==int(np.searchsorted(stamps,r['t']/10+1e-8,side='right'))-1
        rows[frame]=dict(main=stream[r['t']],tick=r['t'],review_key=False,hits=r['hits'])
    same=0
    for r in old:
        i=r['frame']
        assert r['pts']==stamps[i]
        if i in grid:
            same+=1
            assert rows[i]['main']==r['boxes'] and rows[i]['hits']==r['hits']
            rows[i]['review_key']=True
        else:
            rows[i]=dict(main=r['boxes'],tick=None,review_key=True,hits=r['hits'])
    return saved['anchors'],rows,locked,same


def expression(numbers):
    """Keep the FFmpeg expression stack logarithmic without time rounding."""
    if not numbers or sorted(set(numbers))!=list(numbers):
        raise ValueError('Require ordered unique frame numbers')
    if len(numbers)==1:
        n=numbers[0]
        if type(n)!=int or n<0:raise ValueError('Invalid frame id')
        return f'eq(n,{n})'
    i=len(numbers)//2
    return '('+expression(numbers[:i])+'+'+expression(numbers[i:])+')'


def decode(frames, stamps):
    chain=f"select='{expression(frames)}',hwdownload,format=p010le,showinfo,format=bgr24"
    command=['ffmpeg','-nostdin','-v','info','-hwaccel','cuda','-hwaccel_output_format','cuda',
          '-i',str(base.source()),'-map','0:v:0','-an','-sn','-dn','-vf',chain,
          '-fps_mode','passthrough','-f','rawvideo','-pix_fmt','bgr24','pipe:1']
    log=LAB/'decode-balanced-private.log'
    with log.open('wb') as f,subprocess.Popen(command,stdout=subprocess.PIPE,stderr=f) as pipe:
        try:
            size=1920*1080*3
            for index in frames:
                data=pipe.stdout.read(size)
                if len(data)!=size:raise OSError('Incomplete frame, see local log')
                yield index,np.frombuffer(data,np.uint8).reshape(1080,1920,3)
            if pipe.stdout.read(1) or pipe.wait():
                raise OSError('Unexpected frame or decoder failure')
        finally:
            if pipe.poll() is None:pipe.kill()
    txt=log.read_text('utf8',errors='replace')
    first,second=map(int,re.search(r'config in time_base:\s*(\d+)/(\d+)',txt).groups())
    rows=re.findall(r'n:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:',txt)
    if len(rows)!=len(frames) or any(int(n)!=i or abs(int(q)*first/second-stamps[frames[i]])>1.e-6
                                    for i,(n,q) in enumerate(rows)):
        raise ValueError('Decoded PTS mismatch')


def trial():
    prepare()
    if PART.exists() or STAMP.exists():
        raise FileExistsError('Use a different local directory')
    stamps=check_source(video=True)
    places,rows,locked,intersect=joined(stamps)
    weights=Path(os.environ.get('PARKING_WEIGHTS', Path.home()/'OneDrive/Desktop/parking_slot_engine/yolov8m.pt'))
    if digest(weights)!=WEIGHTS:raise ValueError('Keep detector frozen')
    os.environ.update(YOLO_CONFIG_DIR=str(LAB/'yolo'),YOLO_OFFLINE='true',HF_HUB_OFFLINE='1')
    cv.setNumThreads(2)
    import torch, ultralytics
    if ultralytics.__version__!=locked['ultralytics'] or not torch.cuda.is_available():
        raise ValueError('Need archived GPU environment')
    model=ultralytics.YOLO(str(weights))
    mats=exact.projection(read(base.GRID)['monitor_grid']['grid_xy'],1920,1080)
    assert len(mats)==3
    selected=sorted(rows)
    print('Selected source frames',len(selected),'overlap',intersect,flush=True)
    durations=[]
    more=[]
    direct=0
    torch.cuda.reset_peak_memory_stats()
    frequency=Counter((c,p) for rec in sealed()['records'] if rec['t']<SPLIT
                      for c,hits in rec['hits'].items() for p,_ in hits)
    start=perf_counter()
    for frame,raw in decode(selected,stamps):
        reduced=[cv.resize(cv.warpPerspective(raw,h,exact.SIZE),(480,270),interpolation=cv.INTER_AREA)
                 for h in mats]
        t=perf_counter()
        det=model.predict(reduced,**exact.PARAMS)
        alt={str(k):(r.boxes.data[:,:4].cpu().numpy().astype(float)/[480,270,480,270]).tolist()
             for k,r in enumerate(det,1)}
        durations.append((perf_counter()-t)*1e3)
        r=rows[frame]
        local={k:compare_local(places[k],r['main'][k],alt[k]) for k in places}
        assert all(local[k]['direct']==r['hits'][k] for k in places)
        # The source has no cross-view position correspondence. All panels share a monitor frame.
        # There is no position budget when no peer can witness a location.
        sel=decide(local,{},dict.fromkeys(local,0),frequency)
        if any(v for k,v in sel.items() if k!='B'):raise ValueError('Unjustified peer')
        direct+=sum(map(len,r['main'].values()))
        more.append(dict(frame=frame,pts=float(stamps[frame]),**r,auxiliary=alt,local=local))
    wall=perf_counter()-start
    assert len(more)==len(rows) and model.predictor.model.fp16
    stamp=dict(sealed=write(PART,dict(rows=more,positions=places),compact=True),
        code=program(*CODE),parameters=exact.PARAMS,baseline=locked['sealed'],grid_manual=None,
        sha_weights=WEIGHTS,locations=locked['parent'],schedule=locked['timing'],
        grid_source=digest(base.GRID),raw_frame_count=len(stamps),monitor_frames=len(more),
        panels=len(more)*3,intersection_frames=intersect,reconciled_panels=3*len(more),
        primary_boxes=direct,aux_boxes=sum(len(x) for r in more for x in r['auxiliary'].values()),
        successful_peer_links=0,primary_size=list(exact.SIZE),auxiliary_size=[480,270],batch=3,
        gpu=torch.cuda.get_device_name(),ultralytics=ultralytics.__version__,torch=torch.__version__,
        cv=cv.__version__,fp16=True,cold_ms=durations[0],warm_ms=np.percentile(durations[1:],[50,95,99]),
        decoding_selection_detection_seconds=wall,peak_process_mib=psutil.Process().memory_info().peak_wset/2**20,
        peak_torch_mib=torch.cuda.max_memory_allocated()/2**20)
    write(STAMP,stamp)
    print('Frozen',stamp,flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    trial()
