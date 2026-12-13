"""Repeatability of anonymous detection positions. No human references, no vehicle IDs."""
from itertools import product
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
import psutil

from frozen import checked, read, sha, save, HERE, OLD, OUT, MANIFEST
sys.path.insert(0,str(HERE.parent/'clock_geometry'))
from parking_infer import box_iou
from align import one_to_one


def assigned(q,b):
    if not len(q) or not len(b):return {}
    sims=box_iou(q[:,None,:],b[None,:,:])
    good=sims>=.50
    r,c=one_to_one(good*(sims+min(sims.shape)+1))
    assert len(set(r))==len(r)==len(set(c))
    return dict(zip(r.tolist(),c.tolist()))


def endpoint(a,b,past_a,past_b):
    """Rows are endpoint-only detections. Both endpoints compete for the same neighbors."""
    matched=assigned(a,b)
    left=sorted(set(range(len(a)))-set(matched))
    right=sorted(set(range(len(b)))-set(matched.values()))
    n=len(left)
    # Corresponding boxes at the two endpoints remain active competitors at their own locations.
    left_only=a[left]
    right_only=b[right]
    positions_a=np.vstack((left_only,right_only,a[list(matched)]))
    positions_b=np.vstack((left_only,right_only,b[list(matched.values())]))
    count=len(left)+len(right)
    def history(positions,past):
        seen=np.zeros((count,len(past)),dtype=np.int16)
        for j,boxes in enumerate(past):
            indices=[i for i in assigned(positions,boxes) if i<count]
            seen[indices,j]=1
        return seen
    ha=history(positions_a,past_a)
    hb=history(positions_b,past_b)
    visible=np.vstack([ha[:n],hb[n:]])
    missing=np.vstack([hb[:n],ha[n:]])
    assert len(a)-len(b)==len(left)-len(right)
    return dict(direct=len(matched),left=n,right=len(right),
                repeat_front=visible[:,0].tolist(),repeat_other=missing[:,0].tolist(),
                own=visible.sum(1).tolist(),other=missing.sum(1).tolist())


def alternatives(x,y):
    """Per-stream same relative offsets at both endpoints; also return lockstep."""
    dx=np.asarray(y,dtype=np.int32)-np.asarray(x,dtype=np.int32)
    return dict(synchronous=dx.sum(1).tolist(),
        by_stream=dx.T.tolist(),independent=[sum(w) for w in product(*dx.T.tolist())])


def run():
    cache=checked()
    before=perf_counter()
    dataset=read(OLD/'field-observations-local.json')
    rows={x['t']:[np.asarray(x['by_camera_xyxy'][str(c)]).reshape(-1,4)
                   for c in (1,2,3)] for x in dataset['samples']}
    data={}
    for hz in (2,5):
        step=10//hz
        frames=[]
        for i,s in enumerate(cache['ticks']):
            ticks=[s*10-j*step for j in range(hz)] if s else [0]*hz
            samples=[[len(a) for a in rows[k]] for k in ticks]
            assert samples[0]==cache['inputs'][i]
            frames.append(samples)
        detail=[]
        for i in range(1,len(frames)):
            lo=cache['ticks'][i-1]*10
            hi=cache['ticks'][i]*10
            q=alternatives(frames[i-1],frames[i])
            witness=None
            if lo:
                def previous(t,c):
                    return [rows[t-j*step][c] for j in range(1,hz+1)]
                witness=[endpoint(rows[lo][c],rows[hi][c],previous(lo,c),previous(hi,c))
                       for c in range(3)]
            detail.append(dict(offsets=q,witness=witness))
        data[str(hz)]=dict(frames=frames,detail=detail)
    out=OUT/'witness-private.json'
    save(out,data)
    stamp=dict(sealed=sha(out),inputs=read(OUT/MANIFEST)['counts'],code=sha(Path(__file__)),
        observed_times=len(cache['ticks']),hz=[2,5],intervals_with_left_context=len(cache['ticks'])-2,
        seconds=perf_counter()-before,working_peak_mib=psutil.Process().memory_info().peak_wset/2**20)
    save(OUT/'witness-seal.json',stamp)
    print(stamp)


if __name__=='__main__':run()
