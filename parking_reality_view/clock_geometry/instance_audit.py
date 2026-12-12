"""A different annotation target on the same public photos, not a new recording or identity GT."""
from collections import Counter, defaultdict
from pathlib import Path
import json
from time import perf_counter
import tarfile
import argparse
import numpy as np

from base import OUT,read,sha,dump
from decomposition import facts
from align import one_to_one
from parking_infer import VIEWS, box_iou, FEATURES
from parking_detect import DEFAULT
from parking_score import metrics


def annotated(directory, view):
    file=directory/'annotations'/'original'/'cars'/'CNRPark-EXT'/f'cnr-camera-{view}_cars.tar.xz'
    with tarfile.open(file) as stream:
        member=next(f for f in stream if f.name.endswith('.json'))
        records=json.load(stream.extractfile(member))
    times={}
    for entry in records['images']:
        day,h,m,s=Path(entry['file_name']).stem.split('_')
        if int(s)!=0 or entry['width']!=1000 or entry['height']!=750:raise ValueError('Unexpected view')
        key=(view,day,60*int(h)+int(m))
        x,y,w,v=entry['annotationsRectangle']
        times[entry['id']]=(key,np.array([x,y,x+w,y+v])/[1000,750,1000,750])
    labels=defaultdict(list)
    for row in records['annotations']:
        x,y,w,h=row['bbox']
        labels[row['image_id']].append([x/1000,y/750,(x+w)/1000,(y+h)/750])
    return {key:(box,np.asarray(labels[i],float).reshape(-1,4)) for i,(key,box) in times.items()},sha(file)


def allowed(b,rect,condition):
    if condition=='full':return ((b[:,:2]>=rect[:2]) & (b[:,2:]<=rect[2:])).all(1)
    center=(b[:,:2]+b[:,2:])/2
    return ((center>=rect[:2])&(center<=rect[2:])).all(1)


def ratio(t):
    return dict(total=dict(t),precision=t['hits']/t['admitted'] if t['admitted'] else None,
               recall=t['hits']/t['annotated'] if t['annotated'] else None)


def trial(directory):
    start=perf_counter()
    data,_,mapping=facts()
    if sha(OUT/FEATURES)!=read('parking-seal.json')['detector']:raise ValueError('Different observations')
    detections={(r['cam'],r['day'],r['minute']):np.array(r['boxes']).reshape(-1,6)[:,:4] for r in read(FEATURES)}
    hashes={};scores=defaultdict(Counter);photo=Counter()
    by_camera=defaultdict(list)
    for v in VIEWS:
        reference,hashes[str(v)]=annotated(directory,v)
        for r in data['cameras'][str(v)]['frames']:
            if r['day'] not in data['test_days']:continue
            key=(v,r['day'],r['minute'])
            if key not in reference:
                photo.update(not_labelled=1)
                continue
            photo.update(tested=1)
            rect,all_labels=reference[key]
            pix=detections[key]
            links={j:i for i,j in r['hits']}
            for rule in ['center','full']:
                good=allowed(pix,rect,rule)
                labels=all_labels[allowed(all_labels,rect,rule)]
                idx=np.flatnonzero(good)
                sims=box_iou(pix[idx,None],labels[None])
                qi,_=one_to_one((sims>=.5)*(sims+min(sims.shape)+1))
                hits=set(idx[qi])
                scores[rule+'/all'].update(annotated=len(labels))
                by_camera[rule,v].append((len(idx),len(labels),len(hits)))
                for j in range(len(pix)):
                    status='no_recurring_location' if j not in links else (
                       'located' if links[j] in mapping[v] else 'unlocated')
                    for cat in ('all',status):
                        scores[rule+'/'+cat].update(seen=1,admitted=int(good[j]),hits=int(j in hits))
    summary={k:ratio(v) for k,v in scores.items()}
    cameras={}
    for rule in ('center','full'):
        sample={str(c):by_camera[rule,c] for c in VIEWS}
        sample['pooled']=[t for z in sample.values() for t in z]
        cameras[rule]={}
        for view,rows in sample.items():
            p,y,h=np.array(rows).T
            cameras[rule][view]=dict(metrics(p,y),hits=h.sum(),prec=h.sum()/p.sum(),rec=h.sum()/y.sum(),
                                     count_exact_but_unmatched=int(((p==y)&(h!=p)).sum()))
    dump('instance.json',dict(photos=dict(photo),hashes=hashes,scores=summary,count=cameras,
                              duration_s=perf_counter()-start))
    print(photo)
    for name,row in summary.items():print(name,row)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--meta',type=Path,default=DEFAULT.parent)
    trial(p.parse_args().meta)
