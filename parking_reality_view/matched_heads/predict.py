"""Prediction only. A complete checkpoint is committed atomically per chunk."""
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter as clock
import psutil
from lab import (ARMS, HW, LAB, MODEL, N, ROOT, STORE, cv, fixed, logged_pairs, media_files, np,
                 panel_cache, provenance, public_rows, read, sha, vm, write)
from sensor import Sensor, torch, ultralytics

sys.path.insert(0,str(ROOT/'integrated_observer'))
from engine import Panel, joint

SIZE = 50
LENGTHS = {'P':N,'R':N,'Q':124,'points':42,'public':2544}


def inputs(source, photos):
    if source in ('P','Q'):
        if source=='P':
            paths=media_files()
        else:
            paths=[fixed(LAB/f'q{c}.mp4',v) for c,v in enumerate(read(LAB/'inputs.json')['Q'])]
        it=logged_pairs(paths)
        for tick in range(N):
            start=clock()
            k,images=next(it)
            if source=='P' or k%20==0:
                yield k,images,(clock()-start)*1000
        assert next(it,None) is None
    elif source=='R':
        raw=panel_cache()
        for i in range(N):
            start=clock()
            imgs=raw[i].copy()
            yield i,list(imgs),(clock()-start)*1000
    else:
        kind='public' if source=='public' else 'site'
        rows=photos if kind=='public' else [r for r in vm.source('site')[1] if r['review_key']]
        with (STORE/(kind+'-private.bin')).open('rb') as f:
            for i,r in enumerate(rows):
                start=clock()
                images=list(vm.fetch(f,r))
                yield i,images,(clock()-start)*1000


def advance(panels, arm, pack, tick):
    states=[]
    for p,item in zip(panels[arm],pack,strict=True):
        out=p.step(tick/2,item['b'],HW)
        states.append(out['state'])
        assert out['detections']==(len(item['b']) or None)
    return joint([tick]*3,states)


def checkpoint(source, start):
    b=LAB/'runs'/source/f'{start:05}'
    return b.with_suffix('.jsonl'), b.with_suffix('.seal')


def readchunk(source, start, plan):
    data, pin = checkpoint(source,start)
    meta=read(pin)
    assert meta['plan']==plan and meta['source']==source and meta['start']==start
    records=[json.loads(line) for line in fixed(data,meta['sha']).read_bytes().splitlines()]
    assert [x['i'] for x in records]==list(range(start,min(start+SIZE,LENGTHS[source])))
    return records


def commit(source, start, plan, records):
    data,pin=checkpoint(source,start)
    data.parent.mkdir(parents=True,exist_ok=True)
    assert not pin.exists()
    tmp=data.with_suffix('.tmp')
    with tmp.open('w',encoding='utf8',newline='\n') as f:
        for r in records:
            f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    tmp.replace(data)
    write(pin,dict(sha=sha(data),plan=plan,source=source,start=start))


def run_one(source, models, photos, plan):
    t0=clock()
    N1=LENGTHS[source]
    engine={arm:[Panel() for i in range(3)] for arm in ARMS}
    stream=inputs(source,photos)
    for start in range(0,N1,SIZE):
        _,pin=checkpoint(source,start)
        previous=readchunk(source,start,plan) if pin.is_file() else None
        group=[]
        for i in range(start,min(start+SIZE,N1)):
            tick,images,decode=next(stream)
            assert tick==(20*i if source=='Q' else i)
            if previous is not None:
                record=previous[i-start]
                assert record['tick']==tick and len(record['arms'])==4
                if source in ('P','R'):
                    for arm, data in record['arms'].items():
                        assert advance(engine,arm,data,tick)==record['joint'][arm]
                continue
            rec=dict(i=i,tick=tick,decode_ms=decode,arms={},joint={},engine_ms={},bundle_ms={})
            # Round-robin order. No per-source or per-camera tuning.
            for k in range(4):
                arm=ARMS[(i+k)%4]
                t1=clock()
                pack=[models[arm](im,check=source=='public' and i%20==0) for im in images]
                rec['arms'][arm]=pack
                t2=clock()
                if source in ('P','R'):
                    rec['joint'][arm]=advance(engine,arm,pack,tick)
                rec['engine_ms'][arm]=(clock()-t2)*1000
                rec['bundle_ms'][arm]=(clock()-t1)*1000+decode
            group.append(rec)
        if previous is None:
            commit(source,start,plan,group)
        end=min(start+SIZE,N1)
        if end%250==0 or end==N1 or start==0:
            print(source,end,N1,'elapsed seconds',round(clock()-t0,2),flush=True)
    assert next(stream,None) is None
    if source in ('P','R'):
        write(LAB/'runs'/source/'engine.json',
              {a:[v.summary() for v in eng]for a,eng in engine.items()})


def main():
    start=clock()
    if (LAB/'complete.json').exists():
        raise SystemExit('Predictions already frozen')
    cfg=read(LAB/'inputs.json')
    assert cfg['code']==sha(ROOT/'matched_heads/prepare.py')
    fixed(LAB/'raw.bgr',cfg['R'])
    vm.source('site')
    photos=public_rows()
    assert len(photos)==2544
    torch.manual_seed(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    models={a:Sensor(a) for a in ARMS}
    versions=dict(torch=str(torch.__version__),ultralytics=ultralytics.__version__,numpy=np.__version__,
                  opencv=cv.__version__,device=torch.cuda.get_device_name(),python=sys.version.split()[0])
    write(LAB/'plan.json',dict(inputs=sha(LAB/'inputs.json'),archives=vm.RAW,code=provenance(),
          models={k:v[1] for k,v in MODEL.items()},versions=versions,
          params={k:v.params for k,v in models.items()},lengths=LENGTHS,block=SIZE))
    plan=sha(LAB/'plan.json')
    torch.cuda.reset_peak_memory_stats()
    for name in LENGTHS:
        run_one(name,models,photos,plan)
    proof={}
    for name,total in LENGTHS.items():
        proof[name]=[]
        for i in range(0,total,SIZE):
            data,pin=checkpoint(name,i)
            assert read(pin)['plan']==plan
            fixed(data,read(pin)['sha'])
            proof[name].append(sha(pin))
    ms=psutil.Process().memory_info()
    write(LAB/'complete.json',dict(plan=plan,parts=proof,
              summaries={k:sha(LAB/'runs'/k/'engine.json') for k in ('P','R')},
              elapsed_last_process_s=clock()-start,gpu_peak_B=torch.cuda.max_memory_allocated(),
              reserved_peak_B=torch.cuda.max_memory_reserved(),peak_ram_B=getattr(ms,'peak_wset',None)))
    print('all four arms frozen',sha(LAB/'complete.json'),flush=True)


if __name__=='__main__':
    main()
