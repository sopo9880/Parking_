"""IVE01 private I/O. Inference and its two seals have no dependency on label readers."""
from pathlib import Path
import hashlib
import json
import os
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
R=ROOT/'reports/instance-evidence'
PRIOR=ROOT/'matched_heads'
sys.path.insert(0,str(PRIOR))
from lab import HOME, LAB, STORE, vm, fixed, sha, read, write, np, cv, HW, N, NAMES
sys.path.insert(0,str(PRIOR))
from sealed import Sealed

CACHE=HOME/'ParkingInstanceEvidenceIVE01'
assert __debug__ and not any((p/'.git').exists() for p in (CACHE,*CACHE.parents))
CACHE.mkdir(exist_ok=True)
os.environ['YOLO_CONFIG_DIR']=str(CACHE/'settings')
MHP='2d8d1c7a5a76a4bd21aaf512cf07a7f5ec5ab92b3b380f9765ec23a71e093c6a'
XMODEL=(vm.WEIGHTS['Y'][0].parent/'yolo26x-seg.pt',
        '92b3de0065766a17180d6219858717dc9d03cdce8a3ca9576c97fd75aabb64f3')
T85=HOME/'ParkingRealityView85/public/image_2'
T80=HOME/'ParkingRealityView80/kitti/images'
BLOCK=40
SOURCES=('R','P','points','public','strips','road')
BASE=('SE','SN','X','H')


def priors():
    fixed(LAB/'complete.json',MHP)
    return Sealed()


def kit():
    a=sorted(T85.glob('*.png'))
    b=sorted(T80.glob('*.png'))
    assert len(a)==36 and len(b)==6
    return a+b


def strip_ids(rows):
    assert len(rows)==2544
    return [i for i,r in enumerate(rows[:1818]) if i%4==0 or r['source']=='ndis']


def visible(w):
    x=(np.arange(w)+.5)/w
    return np.all(np.abs(x[None]-np.arange(1,6)[:,None]/6)>=1/48,axis=0)


def digests(names):
    return {n:sha(HERE/n) for n in names}


def code():
    pins=digests(['protocol.md','records.py','capture.py'])
    for n in ['lab.py','sensor.py','sealed.py']:
        pins['parent/'+n]=sha(PRIOR/n)
    return pins


def rule_code():
    return digests(['rules.py','resolve.py'])


def part(stage,s,start):
    p=CACHE/stage/s/f'{start:05}'
    return p.with_suffix('.jsonl'),p.with_suffix('.pin')


def open_part(stage,s,start,h):
    path,lock=part(stage,s,start)
    meta=read(lock)
    assert (meta['experiment'],meta['source'],meta['start'])==(h,s,start)
    return fixed(path,meta['sha'])


def put(stage,s,start,h,rows):
    data,pin=part(stage,s,start)
    assert not pin.exists()
    pin.parent.mkdir(parents=True,exist_ok=True)
    tmp=data.with_suffix('.tmp')
    with tmp.open('w',encoding='utf8',newline='\n') as f:
        for r in rows:
            f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    tmp.replace(data)
    write(pin,dict(experiment=h,source=s,start=start,sha=sha(data)))


def finish(stage,plan,lengths,env):
    entries={}
    for s,n in lengths.items():
        entries[s]=[]
        for start in range(0,n,BLOCK):
            data=open_part(stage,s,start,plan)
            with data.open('rb') as f:
                assert sum(1 for row in f)==min(n-start,BLOCK)
            entries[s].append(sha(part(stage,s,start)[1]))
    lock=CACHE/(stage+'.json')
    write(lock,dict(plan=plan,lengths=lengths,pins=entries,resources=env))
    print('locked',stage,sha(lock),flush=True)


class Lock:
    def __init__(self,stage):
        c=read(CACHE/(stage+'.json'))
        self.digest=sha(CACHE/(stage+'.json'))
        self.plan=read(fixed(CACHE/(stage+'-plan.json'),c['plan']))
        self.env=c['resources']
        self.lengths=c['lengths']
        assert self.plan['code']==(code() if stage=='capture' else rule_code())
        assert set(c['lengths'])==set(SOURCES)
        self.tables={}
        for s,n in self.lengths.items():
            self.tables[s]=[]
            for i,h in zip(range(0,n,BLOCK),c['pins'][s],strict=True):
                pin=fixed(part(stage,s,i)[1],h)
                data=open_part(stage,s,i,c['plan'])
                self.tables[s].append((data,read(pin)['sha']))

    def rows(self,s):
        k=0
        for path,h in self.tables[s]:
            with fixed(path,h).open('rb') as f:
                for raw in f:
                    v=json.loads(raw)
                    assert v['i']==k
                    k+=1
                    yield v
        assert k==self.lengths[s]


def union(s,raw,prior):
    """Re-use exact MHP01 panel predictions, preserving the same order as the pixels."""
    if s in ('road','strips'):
        for v in raw.rows(s):
            yield v
        return
    it=(r for r in prior.rows(s) if s!='P' or r['tick']%20==0)
    for v,old in zip(raw.rows(s),it,strict=True):
        assert old['tick']==v['key']
        for a in ('SE','SN'):
            v['models'][a]=old['arms'][a]
        yield v


def after_lock():
    final=Lock('resolved')
    raw=Lock('capture')
    prev=priors()
    assert final.plan['raw']==raw.digest and raw.plan['prior']==prev.sha
    assert final.lengths==raw.lengths
    return prev,raw,final
