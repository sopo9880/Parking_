"""Separate non-grid coverage supplement. Uses only the fixed detector and selection policy."""
import hashlib
import json
from time import perf_counter
from collections import Counter
import psutil

from extract import HOME, SEAL, guard, check, observations, packet
from correspond import io, cv, additions, g, HERE
from rules import Set, proposals

CACHE=HOME/'extra'
CACHE.mkdir(exist_ok=True)
PLAN=CACHE/'plan.json'
FINAL=CACHE/'seal.json'
PATHS={name:CACHE/(name+'.jsonl') for name in ('R','public','new')}


def config():
    return dict(parent=io.sha(SEAL),software=io.sha(HERE/'extend.py'),protocol=io.sha(HERE/'supplement.md'),
                model=io.WEIGHT_SHA,detector=io.sha(io.HERE/'propose.py'),rules=io.sha(io.ive.HERE/'rules.py'))


def lock():
    guard()
    v=io.read(FINAL)
    h=io.read(io.fixed(PLAN,v['plan']))
    assert h['files']==config()
    for k,p in PATHS.items():
        io.fixed(p,v['files'][k])
    return v,h


def exchange(p,d,t,hw):
    added=additions(d)
    if not added:
        return []
    v=d['idx']['V']
    a=Set.load(p['SN'],hw)
    h=Set.load(p['H'],hw)
    independent=Set.load(t,hw)
    obs=proposals(a,independent,v,hw)[0]['S']
    assert obs[:len(v)]==v
    extra=[i-len(a.p) for i in obs[len(v):]]
    assert all(i>=0 for i in extra)
    original=[h.p[i-len(a.p)]for i in added]
    values=g.overlaps(original,independent.p)
    loose=g.match(values,.5)
    unique=g.match(values[:,extra],.5)
    assert len(loose)>=len(unique)
    return [dict(i=i,direct=loose.get(n),separate=extra[unique[n]] if n in unique else None)
            for n,i in enumerate(added)]


def compressed(t):
    return {k:t[k]for k in ('b','m','ms','shape')}


def restore(model,k,plan,im,p):
    raw=CACHE/(k+'.json')
    pin=raw.with_suffix('.sha')
    pixel=hashlib.sha256(im).hexdigest()
    if pin.exists():
        data=io.read(io.fixed(raw,pin.read_text(encoding='ascii')))
        assert data['plan']==plan and data['pixel']==pixel and data['id']==k
        return data['T'],True,io.sha(raw)
    # Entire panel, never an answer box or provided location. Only native output is retained.
    value=compressed(model('T',im,p))
    tmp=raw.with_suffix('.tmp')
    io.write(tmp,dict(id=k,plan=plan,pixel=pixel,T=value))
    tmp.replace(raw)
    digest=io.sha(raw)
    temp_pin=pin.with_suffix('.writing')
    temp_pin.write_text(digest,encoding='ascii')
    temp_pin.replace(pin)
    return value,False,digest


def field(model,refs,plan,stats):
    keys=iter(packet('R'))
    arr=io.panel_cache()
    active=set()
    for i,hw,batch in observations(refs):
        pd=next(keys) if i%20==0 else None
        if pd is not None:
            assert pd['key']==i
        for cam,(p,d) in enumerate(batch):
            if not additions(d):
                continue
            stats['panels']+=1
            im=arr[i,cam]
            if pd is not None:
                prev=pd['views'][cam]
                assert hashlib.sha256(im).hexdigest()==prev['pixel']
                v=compressed(prev['T'])
                ref=None
                stats['reused']+=1
            else:
                v,skip,ref=restore(model,f'{i:04}-{cam}',plan,im,p)
                stats['restored']+=int(skip)
                stats['new']+=1
                if cam not in active:
                    stock,errors=model.verify_stock(im,'T',v)
                    stats.update(stock_images=1,stock_masks=stock,stock_difference=errors)
                    active.add(cam)
            ties=exchange(p,d,v,hw)
            stats['adds']+=len(ties)
            yield dict(i=i,c=cam,test=ties,ref=ref,ms=v['ms'])
            if stats['panels']%60==0:
                print('processed',stats['panels'],'of 385 panels',flush=True)
    assert i==2460 and stats['panels']==385 and stats['adds']==428
    assert next(keys,None) is None and len(active)==3


def outside(refs,name):
    for i,key,hw,batch in io.rows(name,refs):
        (p,d,x,im),=batch
        assert im is None and i==key
        yield dict(i=i,test=exchange(p,d,x['T'],hw))


def save(name,gen):
    path=PATHS[name]
    tmp=path.with_suffix('.writing')
    with tmp.open('w',encoding='utf8',newline='\n') as f:
        for row in gen:
            f.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
    tmp.replace(path)
    return io.sha(path)


def main():
    from collect import torch,Detector,versions,warmup
    assert not FINAL.exists(), 'Read only after sealing'
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.30)
    t0=perf_counter()
    guard()
    refs=check()
    io.fixed(io.LAB/'raw.bgr',refs[0].prep['R'])
    settings=dict(files=config(),environment=versions())
    if not PLAN.exists():
        io.write(PLAN,settings)
    assert io.read(PLAN)==settings
    h=io.sha(PLAN)
    print('checked sources, plan',h,'elapsed',round(perf_counter()-t0,1),flush=True)
    model=Detector()
    warmup(model)
    torch.cuda.reset_peak_memory_stats()
    stats=Counter()
    start=perf_counter()
    pins=dict(R=save('R',field(model,refs,h,stats)))
    info=dict(field_s=perf_counter()-start,max_allocated=torch.cuda.max_memory_allocated(),
              max_reserved=torch.cuda.max_memory_reserved())
    del model
    torch.cuda.empty_cache()
    print('panel pass',stats['panels'],round(info['field_s'],1),flush=True)
    for q in ('public','new'):
        pins[q]=save(q,outside(refs,q))
    info.update(total_s=perf_counter()-t0,peak_wset=getattr(psutil.Process().memory_info(),'peak_wset',None))
    assert config()==settings['files']
    io.write(FINAL,dict(plan=h,files=pins,summary=dict(stats),cost=info))
    lock()
    print('supplement sealed',io.sha(FINAL))


if __name__=='__main__':
    main()
