"""Additional evidence for optional peer hints, using past automatic observations only."""
from collections import defaultdict, Counter
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
import argparse
import os
import sys

import cv2 as cv
import numpy as np
import psutil

from frozen import OLD, HERE, OUT, read, save, sha, checked, MANIFEST, PREV
sys.path.insert(0,str(HERE.parent/'clock_geometry'))
from parking_detect import DEFAULT
from parking_infer import OUTFILE
from assist import LOCATIONS

LOCAL='support-private.json'
SCOPES=('any','not_later','earlier','equal_minute')


def norm(a):
    a=a.astype(np.float32).reshape(-1)
    return a/max(float(np.linalg.norm(a)),1.e-10)


def descriptor(gray,rect):
    h,w=gray.shape
    x,y=np.maximum(0,np.floor(np.array(rect[:2])*[w,h]).astype(int))
    r,b=np.minimum([w,h],np.ceil(np.array(rect[2:])*[w,h]).astype(int))
    if r<=x or b<=y:raise ValueError('Invalid rectangle')
    q=cv.resize(gray[y:b,x:r],(16,16),interpolation=cv.INTER_AREA).astype(np.float32)
    g=np.stack([cv.Sobel(q,cv.CV_32F,dx,dy) for dx,dy in ((1,0),(0,1))])
    return np.concatenate((norm(q-q.mean()),norm(g)))


def lookup(past,cur,cutoff):
    """Use medians of day-specific nearest positive and negative score differences."""
    d=[]
    for day,parts in sorted(past.items()):
        if day>=cutoff:raise ValueError('Reference is not a pre-initialization photo')
        if not parts.get(1) or not parts.get(0):continue
        s=[float(np.max(np.asarray(parts[t])@cur))/2 for t in (1,0)]
        d.append(s[0]-s[1])
    if len(d)<3:return 'insufficient',len(d),None
    delta=median(d)
    return ('aligned' if delta>0 else 'opposed' if delta<0 else 'tie'),len(d),delta


def frozen_inputs():
    checked()
    locked=read(OUT/MANIFEST)['public']
    if sha(OLD/OUTFILE)!=read(OLD/'parking-seal.json')['output']:
        raise ValueError('Stale location training observations')
    stamp=read(OLD/'assist-seal.json')
    if stamp['source']!=locked or stamp['output']!=sha(OLD/LOCATIONS):
        raise ValueError('Peer links changed')
    return read(OLD/OUTFILE),read(OLD/'three-local.json'),read(OLD/LOCATIONS)


def signature_files(folder):
    rows=[]
    for cam in range(1,10):
        for f in sorted((folder/f'camera{cam}').rglob('*.jpg')):
            day,h,m,s=f.stem.split('_')
            if int(s)!=0:raise ValueError('Unexpected precision')
            rows.append((day,60*int(h)+int(m),cam,f))
    return sorted(rows)


def reference_bank(folder,data,models):
    fit=set(data['fit_days'])
    test=set(data['test_days'])
    if not(len(fit)==15 and len(test)==8 and max(fit)<min(test)):
        raise ValueError('Invalid dates')
    targets=defaultdict(set)
    for model in models.values():
        assert set(model['days'])==fit
        for pair in model['retained']:
            for camera,i in pair:targets[camera].add(i)
    values={}
    locations={}
    for v,info in data['cameras'].items():
        c=int(v)
        locations[c]=info['centers']
        for r in info['frames']:
            if r['day'] not in fit:continue
            values[c,r['day'],r['minute']]={i for i,j in r['hits']}
    earlier=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    later={}
    source=sha256()
    files=signature_files(folder)
    if len(files)!=4073:raise ValueError('Need earlier public release')
    for day,m,c,f in files:
        raw=f.read_bytes()
        source.update(str((day,m,c)).encode()+sha256(raw).digest())
        gray=cv.imdecode(np.frombuffer(raw,np.uint8),cv.IMREAD_GRAYSCALE)
        if gray.shape!=(750,1000):raise ValueError('Image size differs')
        for i in sorted(targets[c]):
            point=descriptor(gray,locations[c][i])
            if day in fit:
                present=int(i in values[c,day,m])
                earlier[c,i][day][present].append(point)
            elif day in test:later[c,i,day,m]=point
            else:raise ValueError('Unknown date')
    actual=source.hexdigest()
    if actual!=read(PREV/'parking-detector.json')['sha_inputs']:
        raise ValueError('Photo input hash differs')
    return earlier,later,actual


def scopes(gaps):
    if not gaps:raise ValueError('No supporting camera')
    allowed=['any']
    if min(gaps)<=0:allowed.append('not_later')
    if min(gaps)<0:allowed.append('earlier')
    if 0 in gaps:allowed.append('equal_minute')
    return allowed


def run(folder):
    cv.setNumThreads(2)
    t=perf_counter()
    data,triples,proposals=frozen_inputs()
    bank,queries,h=reference_bank(folder,data,triples['models'])
    extracted=perf_counter()
    seen={}
    results=[]
    for row in proposals:
        c,day=row['target'],row['day']
        clocks=dict(zip(row['cameras'],row['minutes'],strict=True))
        minute=clocks[c]
        for i,support in row['remote']:
            if i in row['direct']:continue
            key=c,i,day,minute
            if key not in seen:
                seen[key]=lookup(bank[c,i],queries[key],day)
            state,n,delta=seen[key]
            gaps=[clocks[v]-minute for v,j in support]
            results.append(dict(day=day,t=minute,c=c,i=i,state=state,n=n,margin=delta,
                gaps=gaps,allowed=scopes(gaps),views=row['cameras'],minutes=row['minutes']))
    cost=perf_counter()-extracted
    if len(results)!=read(OLD/'assist-seal.json')['supplement']:
        raise ValueError('Incorrect proposal count')
    save(OUT/LOCAL,results)
    proof=dict(program=sha(Path(__file__)),source=h,earlier_days=len(data['fit_days']),
          proposals=sha(OLD/LOCATIONS),distinct_checks=len(seen),total=len(results),
          resolved_inputs=len(bank),states=dict(Counter(x['state'] for x in results)),
          peak_mib=psutil.Process().memory_info().peak_wset/2**20,
          extract_wall_s=extracted-t,check_wall_s=cost,sealed=sha(OUT/LOCAL))
    save(OUT/'support-seal.json',proof)
    print(proof)


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--images',type=Path,default=DEFAULT)
    if not __debug__:raise RuntimeError('Enable assertions')
    run(arg.parse_args().images)
