"""Use SR01 locally. Never treat the first picture or a stream reset as an arrival."""
import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter
import numpy as np
import cv2
from common import (LAB,IOROOT,CODE,sha,sig,save,fixed,read,code,environment,require)
from network import Extractor,proposals,initialize,torch
from fit import load_head
from associate import snap,current_only,augment,difference,unmatched

BIN='a9691410f56f1c1dc5abbc4bb987fbe973a74c00d8e2698c1647bf7b606d0723'
MANIFEST='6d841239cdd84bc0ac4333b5b7503d78495867ebe4cc5d68ffe28385693f6755'


def gate(last,t,shape,max_age):
    if last is None:
        return 'first'
    if t<=last[0]:
        return 'order'
    if t-last[0]>max_age:
        return 'gap'
    if last[1].shape!=shape:
        return 'shape'
    return 'ok'


def changes(old,cur,head,cut):
    a,u,x=old
    b,v,y=cur
    all_now,events=proposals(head,u,v,b.shape)
    _,gone=proposals(head,v,u,a.shape)
    added=augment(y,current_only(all_now,cut['allT']))[len(y):]
    inside=snap(current_only(events,cut['T']),y)
    outside=snap(current_only(gone,cut['T']),x)
    return dict(appearance=inside.tolist(),disappearance=outside.tolist(),
                supplemental=added.tolist())


class Stream:
    def __init__(self,extractor,head,cut,max_age):
        self.extractor=extractor
        self.head=head
        self.cut=cut
        self.max_age=max_age
        self.memory={}

    def reset(self,cam):
        self.memory.pop(cam,None)

    def feed(self,cam,t,x):
        require(x.ndim==3 and x.shape[2]==3 and x.dtype==np.uint8,'decoded RGB/BGR picture')
        prior=self.memory.get(cam)
        why=gate(prior,t,x.shape,self.max_age)
        feat,boxes=self.extractor(x)
        current=(x.copy(),feat,boxes)
        transition=changes(prior[1:],current,self.head,self.cut) if why=='ok' else None
        if why!='order':
            self.memory[cam]=(t,*current)
        else:
            self.reset(cam)
        return dict(observed=boxes.tolist(),estimated=transition,history=why)


def open_inputs():
    index=read(fixed(IOROOT/'site-private.json',MANIFEST))
    require(len(index)==166,'development index')
    with fixed(IOROOT/'site-private.bin',BIN).open('rb') as f:
        for item in index:
            require(item['offset']==f.tell(),'stream order')
            im=np.frombuffer(f.read(item['length']),np.uint8).reshape((3,486,864,3))
            require([sig(x) for x in im]==item['pixel'],'panel hash')
            yield item['pts'],im
        require(not f.read(1),'trailing bytes')


def engine(limit):
    initialize()
    cfg=read(LAB/'calibration.json')
    require(cfg['dev']==sha(LAB/'dev-seal.json'),'calibration mismatch')
    return Stream(Extractor(),load_head('T'),cfg['cut'],limit)


def benchmark():
    out=LAB/'runtime.json'
    if out.exists():
        proof=read(out)
        fixed(LAB/'field-private.json',proof['detail'])
        require(proof['code']==sha(__file__),'stale timing')
        print('already measured',proof['timing'])
        return
    stream=engine(12)
    cold=np.zeros((486,864,3),np.uint8)
    for i in range(6):
        stream.feed('warm',i,cold)
    stream.reset('warm')
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times=[]
    records=[]
    counts=[Counter() for _ in range(3)]
    for i,(pts,panels) in enumerate(open_inputs()):
        torch.cuda.synchronize()
        t=perf_counter()
        current=[stream.feed(cam,pts,x) for cam,x in enumerate(panels)]
        torch.cuda.synchronize()
        ms=(perf_counter()-t)*1000
        if i:
            times.append(ms)
        records.append(dict(outputs=current,ms=ms))
        for cam,r in enumerate(current):
            c=counts[cam]
            c.update(observed=len(r['observed']),frames=1)
            require(r['history']==('ok' if i else 'first'),'unexpected stream boundary')
            if r['estimated'] is not None:
                c.update({k:len(v) for k,v in r['estimated'].items()})
                c.update(intervals=1)
        if (i+1)%40==0:
            print(i+1,'triples',round(ms,1),flush=True)
    require(len(times)==165 and len(stream.memory)==3,'panels not independent')
    cost=dict(n=len(times),first=records[0]['ms'],p50_ms=float(np.percentile(times,50)),
              p95_ms=float(np.percentile(times,95)),max_ms=max(times),le500=sum(t<=500 for t in times),
              peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    detail=save(LAB/'field-private.json',records)
    proof=dict(timing=cost,panels=counts,detail=detail,code=sha(__file__),model=sha(LAB/'T-fit.json'),
               config=sha(LAB/'calibration.json'),environment=environment(),max_gap=12)
    save(out,proof,True)
    print('benchmark',cost,counts,flush=True)


def local(previous,now,output):
    dst=output.resolve()
    require(dst.is_relative_to(LAB) and not dst.exists() and dst.suffix.lower()=='.json',
            'choose a new .json file inside SR_STORE')
    stream=engine(1860)
    payload=[]
    for i,path in enumerate([previous,now] if previous else [now]):
        require(path.suffix.lower() in ('.jpg','.jpeg','.png') and path.is_file()
                and path.stat().st_size<=32<<20, 'local photo only')
        raw=path.read_bytes()
        x=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        require(x is not None and x.shape[0]*x.shape[1]<=2**24, 'image too large or unreadable')
        rec=stream.feed('single',i,x)
        payload.append(dict(sha=sig(raw),size=list(x.shape[1::-1]),**rec))
    save(dst,dict(schema='SR01.1',frames=payload))
    print('frames',len(payload),'history',payload[-1]['history'],
          'current observations',len(payload[-1]['observed']))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--benchmark',action='store_true')
    p.add_argument('--previous',type=Path)
    p.add_argument('--current',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.benchmark and not any((a.previous,a.current,a.output)):
        benchmark()
    elif not a.benchmark and a.current and a.output:
        local(a.previous,a.current,a.output)
    else:
        p.error('--benchmark OR [--previous FILE] --current FILE --output PRIVATE_JSON')
