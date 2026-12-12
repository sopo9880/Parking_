"""A private, offline three-stream batch CLI. All files go under a new local folder."""
from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime
import json
import os
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from base import OUT, sha, dump, read
from parking_detect import PARAMS, SYSTEM, WEIGHT, FEATURES
from parking_groups import align_times
from three import fit, infer, save_local, validate


def files(folder):
    # Camera directories label independent input streams, never an area or vehicle ID.
    rows=[]
    for c in (1,2,3):
        sub=folder/f'camera{c}'
        if not sub.is_dir():raise ValueError('Missing camera stream folder')
        for f in sub.rglob('*'):
            if f.is_file() and f.suffix.lower() in {'.jpg','.jpeg','.png'}:
                stamp=datetime.strptime(f.stem,'%Y-%m-%d_%H_%M_%S')
                if stamp.second:raise ValueError('Use single minute-resolution snapshots from the source')
                rows.append((stamp.date().isoformat(),stamp.hour*60+stamp.minute,c,f))
    rows.sort()
    if not rows or len(rows)!=len(set(r[:3] for r in rows)):
        raise ValueError('Empty folder or more than one image at a camera time')
    return rows


def detect(frame_set,weights):
    if sha(weights)!=WEIGHT:raise ValueError('Use the frozen YOLOv8m weights')
    os.environ.update(YOLO_CONFIG_DIR=str(OUT/'yolo'),YOLO_OFFLINE='true',HF_HUB_OFFLINE='1')
    import ultralytics
    model=ultralytics.YOLO(str(weights))
    for d,t,c,path in frame_set:
        img=cv.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv.IMREAD_COLOR)
        if img is None:raise ValueError('Input decode failed')
        h,w=img.shape[:2]
        boxes=model.predict(img,**PARAMS)[0].boxes.data[:,:6].cpu().numpy().astype(float)
        if not model.predictor.model.fp16:raise ValueError('Expected GPU FP16')
        boxes[:,:4]/=[w,h,w,h]
        yield dict(cam=c,day=d,minute=t,boxes=boxes.tolist())


def run(records,outdir):
    if outdir.exists():raise FileExistsError('Choose a new local directory to preserve prior observations')
    outdir.mkdir(parents=True)
    log=outdir/'observations.jsonl'
    start=perf_counter()
    with log.open('x',encoding='utf8') as f:
        for r in records:
            f.write(json.dumps(r,allow_nan=False)+'\n')
    rows=validate([json.loads(row) for row in log.read_text(encoding='utf8').splitlines()])
    seen=perf_counter()
    model=fit(rows)
    save_local(outdir/'locations.json',model)
    ready=perf_counter()
    dates=sorted(set(q['day'] for q in rows))
    direct=defaultdict(dict)
    for q in rows:direct[q['cam'],q['day']][q['minute']]=q
    total=0
    with (outdir/'bundles.jsonl').open('x',encoding='utf8') as sink:
        for d in dates:
            if model['stamp']=='candidate_location_only' and d<=max(model['days']):continue
            views=[direct[v,d] for v in model['views']]
            for times in align_times(*views):
                observation=infer(model,[s[t] for s,t in zip(views,times)])
                record=dict(day=d,minutes=times,**observation)
                sink.write(json.dumps(record,allow_nan=False)+'\n')
                total+=1
    last=perf_counter()
    result=dict(status=model['stamp'],sampled_images=len(rows),same_dates=len(model['days']),
                training_dates=len(model['days']) if model['stamp']=='candidate_location_only' else 0,
                groups=total,observations_hash=sha(log),detector_and_input_s=seen-start,
                location_setup_s=ready-seen,grouping_s=last-ready,
                proposed_location_links=len(model.get('retained',[])),physical_count=None)
    dump('summary.json',result,outdir)
    return result


def main():
    p=ArgumentParser(description='Requires only three timestamped image streams or a local detector cache')
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--folder',type=Path)
    source.add_argument('--jsonl',type=Path)
    source.add_argument('--cnr-replay',action='store_true')
    p.add_argument('--weights',type=Path,default=SYSTEM/'yolov8m.pt')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    repo=Path(__file__).resolve().parents[2]
    if args.output.resolve().is_relative_to(repo):
        raise ValueError('Store observations outside the repository')
    if args.cnr_replay:
        if sha(OUT/FEATURES)!=read('parking-detector.json')['sha_cache']:raise ValueError('Cache changed')
        rows=(r for r in read(FEATURES) if r['cam'] in (1,2,3))
    elif args.jsonl:
        rows=(json.loads(txt) for txt in args.jsonl.read_text(encoding='utf-8-sig').splitlines() if txt.strip())
    else:rows=detect(files(args.folder),args.weights)
    print(run(rows,args.output))


if __name__=='__main__':main()
