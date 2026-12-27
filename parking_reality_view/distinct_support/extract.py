"""Derive local observations from frozen mask packets, never from images or annotations."""
from time import perf_counter
import json
import platform

from correspond import (HERE, ROOT, MODELS, TIME, io, g, np, cv, Pair, Witness, patches,
                        additions, proposals, pooled, slide, match_one)
from rules import per_image
import psutil

HOME=io.HOME/'ParkingDistinctSupportDSA01'
OUT=ROOT/'reports/distinct-support'
assert __debug__ and not any((q/'.git').exists() for q in (HOME,*HOME.parents))
HOME.mkdir(exist_ok=True)
SEAL=HOME/'dsa01.json'
PINS={'pd':'95c33d5e7c971bd6616cc7d404caac5592f6ebb860dcfee3f9088c276dce6dc1',
      **io.PINS}
LENGTHS={'R':2461,'public':1818,'new':128}
ROWS={k:HOME/(k+'.jsonl') for k in LENGTHS}


def code():
    return {s:io.sha(HERE/s) for s in ('protocol.md','checks_plan.md','correspond.py','extract.py')}


def check():
    io.fixed(io.SEALED,PINS['pd'])
    io.guard()
    return io.parents()


def guard():
    result=io.read(SEAL)
    assert result['files']==code() and result['sources']==PINS and result['n']==LENGTHS
    for name,fn in ROWS.items():
        io.fixed(fn,result['parts'][name])
    return result


def open_rows(k):
    with ROWS[k].open(encoding='utf8') as f:
        for i,line in enumerate(f):
            row=json.loads(line)
            assert row['i']==i
            yield row


def observations(ref):
    prev,raw,final=ref
    for i,(u,v) in enumerate(zip(io.ive.union('R',raw,prev),final.rows('R'),strict=True)):
        assert i==u['i']==u['key']==v['i']==v['key']
        assert len(v['out'])==3
        yield i,tuple(u['hw']),list(zip(per_image(u),v['out'],strict=True))


def packet(k):
    h=io.read(io.SEALED)['plan']
    for j in range(0,io.LENGTHS[k],io.BATCH):
        yield from io.read_block(k,j,h)


def contextual(job, view, now, independent_table):
    row={'present':pooled(job(view).values())}
    if independent_table is not None:
        row['independent']=job(independent_table)['T']
    if now is not None:
        for key,offsets in TIME.items():
            vs=[now(a) for a in offsets]
            if all(z is not None for z in vs):
                row[key]=slide([job(z) for z in vs])
    return row


def views(p,hw,heads=MODELS):
    return {k:Witness.make(patches(p[k],hw)) for k in heads}


def measure(p,d,x,hw,site,now=None):
    pairs=[]
    plus=additions(d)
    queue=[] if x is None else list(proposals(p,d,x,hw))
    if site:
        queue=[(ix,r) for ix,r in queue if r['hot']]
    if not (queue or plus):
        return dict(pairs=[],add=[])
    view=views(p,hw) if now is None else now(0)
    independent=views(x,hw,('T',)) if x else None
    banks=patches(p['SN'],hw)+view['H'].masks
    for (i,j),r in queue:
        pair=Pair(banks[i],banks[j])
        def job(v):
            return {k:pair.judge(u) for k,u in v.items() if k!='H' or r['family']=='A'}
        flags=r.pop('flags')
        if flags is not None:
            a=job(view)
            assert [int(a[k]['single'])+2*int(a[k]['dual'])for k in MODELS]==flags
        z=contextual(job,view,now,independent)
        r.update(z,i=i,j=j,min_core=int(pair.areas.min()))
        pairs.append(r)
    added=[]
    cues=dict(d['cues'])
    for i in plus:
        def match(v):
            return {k:{'aux':k!='H' and match_one(banks[i],m),
                       'self':k=='H' and match_one(banks[i],m)} for k,m in v.items()}
        z=contextual(match,view,now,independent)
        assert z['present']['self'] and cues[i]!=0
        added.append(dict(i=i,flags=cues[i],**z))
    return dict(pairs=pairs,add=added)


def site_rows(refs):
    # Only this buffer is retained. Past and retrospective evidence are separate fields.
    confirmed=iter(packet('R'))
    seq=iter(observations(refs))
    buf={}
    cache={}
    count=0
    n=LENGTHS['R']
    for i in range(n):
        while count<min(n,i+124):
            tick,hw,z=next(seq)
            assert tick==count
            buf[tick]=z
            count+=1
        cut=i-124
        if cut>=0:
            buf.pop(cut)
            for c in range(3):
                cache.pop((cut,c),None)
        pd=next(confirmed) if i%20==0 else None
        if pd is not None:
            assert pd['key']==i and pd['i']==i//20 and tuple(pd['hw'])==hw
        results=[]
        for c,(p,d) in enumerate(buf[i]):
            def current(offset):
                key=i+offset
                if key not in buf:
                    assert key<0 or key>=n
                    return None
                if (key,c) not in cache:
                    cache[key,c]=views(buf[key][c][0],hw)
                return cache[key,c]
            x=pd['views'][c] if pd else None
            results.append(measure(p,d,x,hw,True,current))
        yield dict(i=i,views=results)
    assert next(seq,None) is None and next(confirmed,None) is None


def external(refs,key):
    for i,k,hw,inputs in io.rows(key,refs):
        (p,d,x,im),=inputs
        assert im is None and i==k
        yield dict(i=i,views=[measure(p,d,x,hw,False)])


def main():
    assert not SEAL.exists(), 'A completed run already exists'
    cv.setNumThreads(1)
    start=perf_counter()
    h=code()
    refs=check()
    data={}
    step={}
    for name,fn in ROWS.items():
        t=perf_counter()
        tmp=fn.with_suffix('.writing')
        gen=site_rows(refs) if name=='R' else external(refs,name)
        with tmp.open('w',encoding='utf8',newline='\n') as f:
            for i,rec in enumerate(gen):
                assert rec['i']==i
                f.write(json.dumps(rec,allow_nan=False,separators=(',',':'))+'\n')
                if (i+1)%500==0:
                    print(name,i+1,round(perf_counter()-t,1),flush=True)
        assert i+1==LENGTHS[name]
        tmp.replace(fn)
        data[name]=io.sha(fn)
        step[name]=perf_counter()-t
        print(name,'complete',round(step[name],1),flush=True)
    assert h==code()
    info=psutil.Process().memory_info()
    io.write(SEAL,dict(files=h,parts=data,n=LENGTHS,sources=PINS,
                       versions=dict(python=platform.python_version(),opencv=cv.__version__,numpy=np.__version__),
                       seconds=step,total_s=perf_counter()-start,peak_wset=getattr(info,'peak_wset',None)))
    guard()
    print('DSA01 locked',io.sha(SEAL))


if __name__=='__main__':
    main()
