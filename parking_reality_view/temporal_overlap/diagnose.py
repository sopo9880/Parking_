"""Exploratory secondary checks. Primary rules and decision stay fixed."""
import json
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
from datasets import encode
from transfer import CAMERAS, ROOT, N, Transfer, mass_maps, top, normalize, evaluate, dump


def moved(previous,current):
    if not len(previous) or not len(current):
        return np.empty((0,2))
    a,b=np.asarray(previous),np.asarray(current)
    center=lambda x:(x[:,:2]+x[:,2:4])/2
    d=np.linalg.norm(center(a)[:,None]-center(b),axis=-1)
    d[a[:,None,5]!=b[:,5]]=np.inf
    pick=d.argmin(0)
    j=np.arange(len(b))
    size=b[:,2]-b[:,0]
    move=(d.argmin(1)[pick]==j)&(d[pick,j]>=.1*size)&(d[pick,j]<=size)
    return center(b)[move]/[864,486]


def yolo(archive):
    # Align the earliest evaluation query to a 1 s YOLO history fully after 650 s.
    with (archive/'detections.jsonl').open() as f:
        boxes=dict(map(json.loads,f))
    return [[moved(boxes[i-10][cam],boxes[i][cam]) if i>=10 else np.empty((0,2))
             for cam in range(3)] for i in range(0,12301,5)]


def check(frame,train,test):
    src,strength=mass_maps(train)
    val,vstrength=mass_maps(test)
    scores={}
    local={}
    for i,j in permutations(range(3),2):
        key=CAMERAS[i]+'__'+CAMERAS[j]
        model=Transfer.fit(src[:,i],src[:,j],strength[:,i])
        if model is None:continue
        outputs=model.predict(val[:,i],vstrength[:,i])
        outputs={k:np.where((val[:,i].sum(1)>0)[:,None],p,model.prior) for k,p in outputs.items()}
        hist=np.concatenate([f[j] for f in frame[2:1181]],axis=0)
        prior=normalize(encode(hist).sum(0))
        outputs['yolo_prior']=np.broadcast_to(prior,outputs['transfer'].shape)
        scores[key]={}
        for lead in (0,2):
            # val starts at t=650.5. Exclude first static-history half second.
            indices=np.arange(1,len(test)-lead)
            targets=[frame[1301+t+lead][j] for t in indices]
            idx=np.repeat(indices,list(map(len,targets)))
            if not len(idx):continue
            q=np.concatenate(targets)
            bins=np.clip(np.floor(q*[18,10]).astype(int),0,[17,9])
            cell=bins[:,1]*18+bins[:,0]
            hits={k:top(p)[idx,cell] for k,p in outputs.items()}
            records={k:v.mean() for k,v in hits.items()}
            data=dict(**records,n=len(idx),frames=len(np.unique(idx)),src_active=int((val[idx,i].sum(1)>0).sum()))
            scores[key][str(lead/2)]=data
            local[key+'_'+str(lead)]=np.c_[idx,cell,hits['transfer'],hits['yolo_prior']]
    np.savez_compressed(ROOT/'local-yolo-validation.npz',**local)
    return scores


def stress(train,test):
    a,s=mass_maps(train)
    b,w=mass_maps(test)
    result={}
    for i,j in permutations(range(3),2):
        tag=CAMERAS[i]+'__'+CAMERAS[j]
        model=Transfer.fit(a[:,i],a[:,j],s[:,i])
        if not model:continue
        guess=model.predict(b[:,i],w[:,i])
        pairs=np.flatnonzero((a[:,i].sum(1)>0)&(a[:,j].sum(1)>0))
        wrong=Transfer.fit(a[pairs,i],a[np.roll(pairs,len(pairs)//2),j],s[pairs,i])
        guess['shift_fit']=wrong.predict(b[:,i],w[:,i])['transfer']
        guess['same_pixel']=b[:,i]
        result[tag]=evaluate(guess,b[:,i],b[:,j],np.arange(len(b))//120)
    return result


if __name__=='__main__':
    arrays=np.load(ROOT/'local-only.npz')
    raw=(arrays['raw_fit'],arrays['raw_val'])
    gate=(arrays['fit'],arrays['val'])
    exterior=tuple(np.maximum(x-y,0) for x,y in zip(raw,gate))
    scores=check(yolo(Path(sys.argv[1])),*raw)
    result=dict(boxes=scores,raw=stress(*raw),primary=stress(*gate),exterior=stress(*exterior))
    dump('diagnostics.json',result)
    for k,v in scores.items():
        print(k,[(d['n'],*[round(d[c],3) for c in ['prior','yolo_prior','transfer']]) for d in v.values()])
    for k in ('raw','primary','exterior'):
        print(k,[(t,v['both'],*[round(v.get(n) or 0,3) for n in ['shift_fit','same_pixel','transfer','min_leave_one_block']])
                 for t,v in list(result[k].items())[:3]])

