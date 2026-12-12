"""EPFL multi-class: predict unseen-view vehicle center area before reading annotations."""
from io import BytesIO
from itertools import permutations
from time import perf_counter
import zipfile
import numpy as np
import cv2 as cv
from datasets import asset
from transfer import (N, ROWS, COLS, ROOT, grid_change, dump, mass_maps,
                      Transfer, top, checksum)


def infer():
    images=[]
    with zipfile.ZipFile(asset('epfl-images.zip')) as z:
        for camera in range(6):
            frames=np.array([cv.imdecode(np.frombuffer(z.read(f'c{camera}/{i:08}.jpg'),np.uint8),
                                          cv.IMREAD_GRAYSCALE) for i in range(1,243)])
            assert frames.shape==(242,288,360)
            reference=np.median(frames[:121],axis=0).astype(np.uint8)
            images.append([grid_change(reference,im) for im in frames])
    maps,s=mass_maps(np.array(images).transpose(1,0,2))
    masks={}
    for i,j in permutations(range(6),2):
        model=Transfer.fit(maps[:121,i],maps[:121,j],s[:121,i])
        if not model:continue
        choices=model.predict(maps[121:,i],s[121:,i])
        for k,g in choices.items():
            masks[f'{i}_{j}_{k}']=top(np.where((maps[121:,i].sum(1)>0)[:,None],g,model.prior))
    np.savez_compressed(ROOT/'epfl-only.npz',**masks)


def rare(test,history):
    # For each development image, check whether at least one car occupied the location.
    if not len(test):return np.zeros(0,bool)
    a=test[:,None,:]
    b=np.concatenate(history)[None]
    lo=np.maximum(a[...,:2],b[...,:2])
    hi=np.minimum(a[...,2:],b[...,2:])
    area=lambda z:np.prod(z[...,2:]-z[...,:2],axis=-1)
    inter=np.prod(np.maximum(hi-lo,0),axis=-1)
    match=inter/(area(a)+area(b)-inter)>=.5
    keys=np.repeat(np.arange(len(history)),list(map(len,history)))
    return np.array([len(np.unique(keys[row]))<.2*len(history) for row in match])


def labels():
    result=[]
    with zipfile.ZipFile(asset('multiclass_ground_truth.zip')) as z:
        for camera in range(6):
            rows=[]
            for i in range(1,243):
                name=f'bounding_boxes_EPFL_cross/gt_files242_car/visible_frame/det_frame{i}_cam{camera}.txt'
                if name not in z.namelist():
                    rows.append(np.empty((0,4)))
                else:
                    x=np.loadtxt(BytesIO(z.read(name)),ndmin=2)
                    assert x.shape[1]==4 and (x[:,2:]>x[:,:2]).all()
                    rows.append(x)
            test=np.concatenate(rows[121:])
            grid=np.clip(np.floor((test[:,:2]+test[:,2:])*.5/[360,288]*[COLS,ROWS]),
                         0,[COLS-1,ROWS-1]).astype(int)
            result.append(dict(count=sum(map(len,rows)),idx=np.repeat(np.arange(121),list(map(len,rows[121:]))),
                               cells=grid[:,1]*COLS+grid[:,0],rare=rare(test,rows[:121])))
    return result


def evaluate():
    path=ROOT/'epfl-only.npz'
    h=checksum(path)
    predictions=np.load(path)
    gt=labels()
    result={}
    for category in ['all','rare']:
        entries={}
        for i,j in permutations(range(6),2):
            if f'{i}_{j}_transfer' not in predictions:continue
            y=gt[j]
            use=y['rare'] if category=='rare' else np.ones(len(y['idx']),bool)
            ix,cell=y['idx'][use],y['cells'][use]
            entries[f'{i}-{j}']=dict(n=int(use.sum()),**{
                k:int(predictions[f'{i}_{j}_{k}'][ix,cell].sum()) for k in ['prior','global_only','transfer']})
        n=sum(v['n'] for v in entries.values())
        result[category]=dict(unique_targets=sum(len(y['cells']) if category=='all' else int(y['rare'].sum()) for y in gt),
            prediction_targets=n, pairs=entries,
            coverage={k:sum(row[k] for row in entries.values())/n for k in ['prior','global_only','transfer']})
    result['labels_read']=sum(v['count'] for v in gt)
    result['predictions_sha256']=h
    return result


if __name__=='__main__':
    start=perf_counter()
    infer()
    result=evaluate()
    result['seconds']=perf_counter()-start
    dump('epfl.json',result)
    print(result['labels_read'],result['all']['coverage'],result['rare']['coverage'],result['seconds'])
