"""Predict all geometry and event proposals before unlocking test labels."""
import argparse
from collections import Counter
import time
import numpy as np
import cv2
from common import (LAB,PK,CNR,CONDITIONS,CODE,H_SHA,image,load_split,require,environment,fixed,
                    sample,group,sha,sig,read,save,code,chain,dump)
from network import initialize,proposals,Extractor,High,torch
from fit import load_head
from associate import difference,decide,json_arrays

SCOPE = (*CODE,'associate.py','predict.py','calibrate.py')
STRESS = 96


def config(stage):
    base = dict(code=code(SCOPE),split=sha(LAB/'split.json'),stage=stage,env=environment(),
                head={k:sha(LAB/(k+'-fit.json')) for k in ('S','T')},H=H_SHA)
    if stage=='test':
        base['cut'] = sha(LAB/'calibration.json')
        base['dev'] = sha(LAB/'dev-seal.json')
    return base


def packet(stage,i):
    return LAB/stage/f'{i:05d}.json'


def stress_map(data):
    selected = {}
    for cam in CONDITIONS:
        ns = [j for j,(_,v) in enumerate(data['test']) if group(data['frames'][str(v)]['cam'])==cam]
        for k,i in enumerate(sample(ns,STRESS)):
            selected[i] = k
    return selected


def cover(frame,index):
    """Synthetic opaque stripe, indexed independently of detections and truth."""
    w = frame.shape[1]
    left = int(w*(.04+.18*(index%4)))
    right = left + round(.35*w)
    out = frame.copy()
    out[:,left:right]=114
    return out,[left,right]


def infer(past,cur,spatial,temporal,high=None):
    a,u,prev = past
    b,v,now = cur
    require(a.shape==b.shape and u.shape==v.shape,'changed camera shape')
    high_boxes = high(b) if high is not None else np.empty((0,4))
    packet = {'I0':prev, 'I':now, 'H':high_boxes}
    for key,r,s,x,y,boxes in (('in',a,b,u,v,now),('out',b,a,v,u,prev)):
        packet[key+'D'] = difference(r,s,boxes)
        whole,packet[key+'T'] = proposals(temporal,x,y,b.shape)
        single,packet[key+'S'] = proposals(spatial,y,y,b.shape)
        _,packet[key+'N'] = proposals(temporal,y,y,b.shape)
        if key=='in':
            packet['allT'],packet['allS'] = whole,single
    return {k:z.tolist() for k,z in packet.items()}


def get_features(extractor,frame):
    x,boxes = extractor(frame)
    return frame,x,boxes


def seal(stage,data):
    rows = data[stage]
    conf = config(stage)
    require(read(LAB/(stage+'-config.json'))==conf,'changed inference recipe')
    sel = stress_map(data) if stage=='test' else {}
    counts, hashes, outcomes = Counter(),[],[]
    for i,(a,b) in enumerate(rows):
        p = packet(stage,i)
        val = read(p)
        require(val['index']==i and val['inputs']==[data['frames'][str(k)]['pixel'] for k in (a,b)],
                'image pair changed')
        require(('stress' in val)==(i in sel),'stress selection changed')
        hashes.append(sha(p))
        outcomes.append(sig(dump(val['decisions'] if stage=='test' else val['raw'])))
        counts[group(data['frames'][str(b)]['cam'])]+=1
    return dict(n=len(rows),groups=dict(counts),samples=len(sel),outputs=chain(hashes),
                decisions=chain(outcomes),config=sha(LAB/(stage+'-config.json')))


def verify(stage):
    data = load_split()
    audit = seal(stage,data)
    require(audit==read(LAB/(stage+'-seal.json')),'pair ledger modified')
    return audit


def predict(stage):
    initialize()
    data = load_split()
    if stage=='test':
        from calibrate import locked_cut
        cut = locked_cut()
        sel = stress_map(data)
    else:
        sel = {}
    cfg = config(stage)
    save(LAB/(stage+'-config.json'),cfg,True)
    extractor,high = Extractor(), High() if stage=='test' else None
    single,temporal = load_head('S'),load_head('T')
    frame = np.zeros((720,1280,3),np.uint8)
    blank = get_features(extractor,frame)
    infer(blank,blank,single,temporal,high)
    prior_id = prior = None
    started = time.perf_counter()
    for i,(u,v) in enumerate(data[stage]):
        path = packet(stage,i)
        if path.exists():
            continue
        a,b = [data['frames'][str(n)] for n in (u,v)]
        require(a['cam']==b['cam'] and a['day']==b['day'] and 0<b['sec']-a['sec']<=1860,
                'pair split crossed a recording')
        p = prior if prior_id==u else get_features(extractor,image(a)[1])
        q = get_features(extractor,image(b)[1])
        rec = dict(index=i,inputs=[a['pixel'],b['pixel']],raw=infer(p,q,single,temporal,high))
        prior_id,prior = v,q
        if stage=='test':
            rec['decisions'] = json_arrays(decide(rec['raw'],cut))
            if i in sel:
                occluded,band = cover(q[0],sel[i])
                case = infer(get_features(extractor,occluded),q,single,temporal)
                rec['stress'] = dict(band=band,raw=case,decisions=json_arrays(decide(case,cut)))
        save(path,rec)
        if (i+1)%100==0:
            print(stage,i+1,'/',len(data[stage]),'seconds',round(time.perf_counter()-started,1),flush=True)
    require(config(stage)==cfg,'code changed during inference')
    proof = seal(stage,data)
    digest = save(LAB/(stage+'-seal.json'),proof,True)
    print('sealed',stage,digest,proof,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['dev','test'])
    parser.add_argument('--verify',action='store_true')
    a=parser.parse_args()
    if a.verify:
        print(verify(a.stage))
    else:
        predict(a.stage)
