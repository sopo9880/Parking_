"""Local-only 2 Hz contrast-transfer audit. No ground truth, identities or labels."""
import argparse
from itertools import permutations
import json
from pathlib import Path
import time

import cv2 as cv
import numpy as np
from transfer import (CAMERAS, ROOT, ACTIVE, COLS, ROWS, Transfer, checksum, dump,
                      evaluate, grid_change, holm, mass_maps, top)


def masked(shape, *boxes):
    h,w = shape
    mask = np.zeros(shape, np.uint8)
    for frame in boxes:
        for x,y,r,b,*_ in frame:
            x1,y1 = np.floor([x*w/864, y*h/486]).astype(int)
            x2,y2 = np.ceil([r*w/864, b*h/486]).astype(int)
            mask[max(0,y1):min(h,y2),max(0,x1):min(w,x2)] = 1
    return mask


def extract(folder):
    meta = json.loads((folder/'capture.json').read_bytes())
    if tuple(meta['camera_keys'])!=CAMERAS or meta['imgsz']!=960:
        raise ValueError("Camera order or resolution changed")
    gray = np.load(folder/'gray.npy',mmap_mode='r')
    with (folder/'detections.jsonl').open(encoding='utf8') as f:
        samples = list(map(json.loads,f))
    ticks = [i for i in range(12301) if i%2==0 or i%5==0]
    if [t for t,_ in samples]!=ticks or gray.shape!=(len(ticks),3,122,216):
        raise ValueError("Need matching 2/5 Hz union cache")
    ids = np.flatnonzero(np.array(ticks)%5==0)
    matrices = []
    # Neither interval uses the previous interval's frames, statistics or track state.
    for first,last in [(0,590),(650,1230)]:
        raw, gated = [], []
        for i,j in zip(ids[first*2:last*2],ids[first*2+1:last*2+1],strict=True):
            a, b = gray[i],gray[j]
            masks = [masked(a.shape[1:],samples[i][1][k],samples[j][1][k]) for k in range(3)]
            pairs = [grid_change(a[k],b[k],masks[k]) for k in range(3)]
            raw.append([p[0] for p in pairs])
            gated.append([p[1] for p in pairs])
        matrices.append(dict(raw=np.stack(raw), gated=np.stack(gated)))
    return matrices


def experiment(train,test):
    a,wa = mass_maps(train)
    b,wb = mass_maps(test)
    block = np.arange(len(b))//40
    scores = {}
    # Keep time-specific predictions in local storage only.
    predictions = {}
    for i,j in permutations(range(3),2):
        tag=CAMERAS[i]+'__'+CAMERAS[j]
        model=Transfer.fit(a[:,i],a[:,j],wa[:,i])
        guess=model.predict(b[:,i],wb[:,i]) if model else None
        stats=evaluate(guess,b[:,i],b[:,j],block)
        stats['fit_n']=model.training_pairs if model else 0
        if guess:
            predictions[tag]=guess['transfer'].astype('float32')
            predictions[tag+'__prior']=model.prior.astype('float32')
            # Fixed target-channel time offsets, independent re-selection of paired support.
            shifts={}
            for step in [-10,-2,-1,0,1,2,10]:
                ix=np.arange(max(0,-step),min(len(b),len(b)-step))
                y=b[ix+step,j]
                both=(b[ix,i].sum(1)>0)&(y.sum(1)>0)
                diff=top(guess['transfer'][ix])-top(guess['global_only'][ix])
                shifts[str(step*.5)]=dict(n=int(both.sum()),
                    gain=(diff[both]*y[both]).sum(1).mean() if both.any() else None)
            stats['lag_diagnostics_s']=shifts
        scores[tag]=stats
    holm(list(scores.values()))
    paired=[]
    for i,j in permutations(CAMERAS,2):
        if i<j and scores[i+'__'+j]['pass_direction'] and scores[j+'__'+i]['pass_direction']:
            paired.append([i,j])
    return dict(directions=scores,pass_pairs=paired),predictions


def controls(train,test):
    # Anonymous pseudo-view from an exact 180-degree image rotation.
    transformed=[np.stack([m[:,0],m[:,0,::-1],m[:,1]],axis=1) for m in (train,test)]
    positive=experiment(*transformed)[0]['directions']['top_left__bottom_left']
    shifted=transformed[1].copy()
    shifted[:,1]=np.roll(shifted[:,1],len(test)//2,axis=0)
    negative=experiment(transformed[0],shifted)[0]['directions']['top_left__bottom_left']
    return dict(rotated_view=positive,desynchronized=negative)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    ROOT.mkdir(exist_ok=True,parents=True)
    t=time.perf_counter()
    hashes={f:checksum(args.folder/f) for f in ['detections.jsonl','gray.npy','capture.json']}
    train,test=extract(args.folder)
    duration=time.perf_counter()-t
    primary,pred=experiment(train['gated'],test['gated'])
    raw,_=experiment(train['raw'],test['raw'])
    check=controls(train['gated'],test['gated'])
    np.savez_compressed(ROOT/'local-only.npz',**pred,fit=train['gated'],val=test['gated'],
                        raw_fit=train['raw'],raw_val=test['raw'])
    report=dict(inputs=hashes,intervals=[[0,590],[650,1230]],grid=[COLS,ROWS],cutoff=ACTIVE,
                train_samples=len(train['gated']),evaluation_samples=len(test['gated']),
                primary=primary,no_boxes=raw,controls=check,
                extract_s=duration,total_s=time.perf_counter()-t)
    dump("field.json",report)
    print("run",round(report['total_s'],2),"s",primary['pass_pairs'])
    for group in [primary['directions'],raw['directions'],check]:
        for k,v in group.items():
            print(k,v['both'],v['blocks'],*[round(v.get(n) or 0,4) for n in
                ('prior','global_only','transfer','over_rotated','p_holm')],v['pass_direction'])


if __name__=='__main__':
    main()
